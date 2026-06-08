import os
import math
from collections import defaultdict

import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.amp import autocast, GradScaler
import torch.nn.functional as F

import clip  # openai/clip
import numpy as np
import scipy.stats
from tqdm import tqdm
import random
# ===== project-specific utils =====
from utils import (
    _preprocess2, _preprocess3, 
    set_dataset_video_aigc, 
    convert_models_to_fp32, get_logger, log_and_print,
)
from MNL_Loss import loss_m3

print("LGVQ:ALIGNMENT")
def set_seed(seed=42):
    random.seed(seed)          # Python 随机模块
    np.random.seed(seed)        # Numpy 随机模块
    torch.manual_seed(seed)      # PyTorch CPU 随机种子
    torch.cuda.manual_seed(seed) # 当前 GPU
    torch.cuda.manual_seed_all(seed) # 所有 GPU（多卡）
    torch.backends.cudnn.deterministic = True  # 确保可复现
    torch.backends.cudnn.benchmark = False   # 关闭自动优化以确保一致性

set_seed(42)


# ---------------------------------------------------
# ---------------- Hyper-parameters -----------------
# ---------------------------------------------------
checkpoint_dir = "VQA_PromptFirst_Then_VisualLoRA/16" 
os.makedirs(checkpoint_dir, exist_ok=True)

pure_quality_words = ["poor", "bad", "fair", "good", "perfect"]
N_PROMPTS = len(pure_quality_words) 
n_ctx = 6 

# VQA 参数
NUM_FRAMES = 5 
MOS_SCORES = torch.tensor([20, 40, 60, 80, 100]) 
#MOS_SCORES = torch.tensor([0,2,4,6,8])
#MOS_SCORES = torch.tensor([1,2,3,4,5])
# training params
device          = "cuda:2" if torch.cuda.is_available() else "cpu"
freeze_epochs   = 0  #阶段一结束的 epoch

# 学习率设置
lora_lr         = 2e-4  # LoRA 学习率
prompt_lr       = 5e-4  
head_lr         = 5e-4  
num_epoch       = 50
bs              = 16
train_patch     = 9 
num_workers     = 8
max_grad_norm   = 0.5
#lora_r          = 16     # LoRA Rank
#lora_r         = 8       # 最原始的
lora_r = 8
preprocess2 = _preprocess2()
preprocess3 = _preprocess3()

eos_id = 49407 
print("rank = 8")
# ===================================================================
# ====================  LoRA Implementation  ========================
# ===================================================================
class LoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, r=4, alpha=1):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features
        
        # 冻结原始权重
        self.weight = original_linear.weight
        self.bias = original_linear.bias
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

        # LoRA 权重 (Trainable)
        self.lora_A = nn.Parameter(torch.zeros((r, self.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r)))
        self.scaling = alpha / r

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # 原始路径 (Frozen)
        base_out = F.linear(x, self.weight, self.bias)
        # LoRA 路径 (Trainable)
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

def apply_lora_to_visual(clip_model, r=4):
    """
    将 LoRA 注入到 CLIP Visual Transformer 的 MLP 层。
    """
    print(f"Injecting LoRA (rank={r}) into Visual Encoder MLP layers...")
    visual_transformer = clip_model.visual.transformer
    
    for i, block in enumerate(visual_transformer.resblocks):
        # 替换 MLP 中的 c_fc (Linear)
        if isinstance(block.mlp.c_fc, nn.Linear):
            block.mlp.c_fc = LoRALinear(block.mlp.c_fc, r=r)
        
        # 替换 MLP 中的 c_proj (Linear)
        if isinstance(block.mlp.c_proj, nn.Linear):
            block.mlp.c_proj = LoRALinear(block.mlp.c_proj, r=r)

# ===================================================================
# ========================  Modules  ================================
# ===================================================================

class TemporalTransformer(nn.Module):
    def __init__(self, d_model=N_PROMPTS, nhead=N_PROMPTS, num_layers=2, num_frames=NUM_FRAMES):
        super(TemporalTransformer, self).__init__()
        self.d_model = d_model
        self.positional_embedding = nn.Parameter(torch.zeros(1, num_frames, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_projection = nn.Identity() if d_model == 5 else nn.Linear(d_model, 5)

    def forward(self, x):
        seq_len = x.size(1)
        x = x + self.positional_embedding[:, :seq_len, :]
        transformer_out = self.transformer_encoder(x)
        video_feats = transformer_out.mean(dim=1)
        return self.final_projection(video_feats)

class PromptLearner(nn.Module):
    def __init__(self, clip_model, pure_words, n_ctx=6):
        super().__init__()
        self.clip_model = clip_model
        d_model = clip_model.token_embedding.weight.shape[1]
        self.n_ctx = n_ctx
        self.ctx = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
        self.pure_words = pure_words

    def forward(self, prompts):
        batch_size = len(prompts)
        pure_texts = [f"a photo with {w} quality" for _ in prompts for w in self.pure_words]
        all_texts = pure_texts
        tokenized = torch.cat([clip.tokenize(t, truncate=True) for t in all_texts], dim=0).to(self.ctx.device)
        tok_emb = self.clip_model.token_embedding(tokenized)
        
        n_ctx = self.n_ctx
        ctx = self.ctx.unsqueeze(0).expand(tok_emb.size(0), -1, -1) 
        prefix = tok_emb[:, :1]; suffix = tok_emb[:, 1:] 
        tok_emb = torch.cat([prefix, ctx, suffix[:, :-self.n_ctx]], dim=1)

        x = tok_emb + self.clip_model.positional_embedding
        x = x.permute(1, 0, 2)
        x = self.clip_model.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.clip_model.ln_final(x)

        pure_tok = tokenized
        eos_positions = (pure_tok == eos_id).float().argmax(dim=-1) + n_ctx
        eos = x[torch.arange(x.size(0), device=self.ctx.device), eos_positions]
        eos = eos @ self.clip_model.text_projection
        all_feats = eos.view(batch_size, len(self.pure_words), -1)
        return all_feats / all_feats.norm(dim=-1, keepdim=True)

class CustomCLIP_VQA(nn.Module):
    def __init__(self, clip_model, pure_words, n_ctx):
        super().__init__()
        self.clip = clip_model
        self.prompt_learner = PromptLearner(clip_model, pure_words, n_ctx)
        self.logit_scale = clip_model.logit_scale
        self.logit_scale.requires_grad = False

    def encode_image(self, x):
        z = self.clip.encode_image(x)
        return z / z.norm(dim=-1, keepdim=True)

    def encode_text(self, prompts):
        return self.prompt_learner(prompts)

def forward_vqa(model, temporal_model, images, prompts):
    B, N_frames, N_patch = images.shape[:3]
    img_f = model.encode_image(images.view(-1, *images.shape[3:])) 
    txt_f = model.encode_text(prompts)  
    txt_f_flat = txt_f.unsqueeze(1).unsqueeze(1).expand(-1, N_frames, N_patch, -1, -1).reshape(-1, N_PROMPTS, txt_f.size(-1))
    
    logits_flat = model.logit_scale.exp() * torch.einsum('md, mkd->mk', img_f, txt_f_flat)
    logits_per_image = logits_flat.view(B, N_frames, N_patch, N_PROMPTS)
    
    logits_avg_patch = logits_per_image[:, :, :N_patch - 1, :].mean(dim=2) 
    logits_whole_img = logits_per_image[:, :, -1, :]              
    logits_per_frame = (logits_avg_patch + logits_whole_img) / 2.0
    
    logits_per_video = temporal_model(logits_per_frame) 
    probs_per_video = F.softmax(logits_per_video, dim=1)
    preds = (probs_per_video @ MOS_SCORES.to(probs_per_video.device).float())
    return preds

# -------------------------------------------------------------------
# [修复] 参数分组：防止递归包含 CLIP 参数
# -------------------------------------------------------------------
def param_groups_lr(model, temporal_model, base_lr=lora_lr):
    lr2params = defaultdict(list)
    
    # 1. Prompt Learner (排除 clip_model)
    prompt_params = []
    for name, p in model.prompt_learner.named_parameters():
        if "clip_model" not in name and p.requires_grad:
            prompt_params.append(p)
    lr2params[prompt_lr].extend(prompt_params)
    
    # 2. Temporal Head
    lr2params[head_lr].extend([p for p in temporal_model.parameters() if p.requires_grad])
    
    # 3. CLIP Visual LoRA Params
    lora_params = []
    for name, p in model.clip.named_parameters():
        if "lora_" in name and p.requires_grad:
            lora_params.append(p)
    
    if lora_params:
        lr2params[base_lr].extend(lora_params)
            
    return [{"params": params, "lr": lr} for lr, params in lr2params.items()]

def train_one_epoch(model, temporal_model, opt, loader, epoch, scaler):
    model.train()
    temporal_model.train()
    acc_loss = 0.0
    
    trainable_params = [p for p in model.parameters() if p.requires_grad] + \
                       [p for p in temporal_model.parameters() if p.requires_grad]

    loop = tqdm(loader, desc=f"Epoch {epoch}")
    for batch in loop:
        imgs = batch["I"].to(device) 
        mos = batch["mos"].to(device).float()
        prompts = batch["prompt"]  
        
        opt.zero_grad()
        with autocast(device_type=device.split(':')[0], enabled=device.startswith('cuda')):
            preds = forward_vqa(model, temporal_model, imgs, prompts)
            loss = loss_m3(preds, mos).mean()
            
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        scaler.step(opt); scaler.update()
        
        convert_models_to_fp32(model.clip) 
        
        acc_loss += loss.item()
        loop.set_postfix(loss = acc_loss / (loop.n + 1))
    return acc_loss / len(loader)

def evaluate(model, temporal_model, loader):
    model.eval()
    temporal_model.eval()
    q_mos, q_hat = [], []
    with torch.no_grad():
        for batch in loader:
            imgs = batch["I"].to(device)
            mos = batch["mos"].to(device).float()
            prompts = batch["prompt"]  
            preds = forward_vqa(model, temporal_model, imgs, prompts)
            q_mos.extend(mos.cpu()); q_hat.extend(preds.cpu())
    
    q_mos_np = np.array(q_mos)
    q_hat_np = np.array(q_hat)
    srcc = scipy.stats.mstats.spearmanr(q_mos_np, q_hat_np)[0]
    plcc = scipy.stats.pearsonr(q_mos_np, q_hat_np)[0]
    
    # 【新增】计算 KRCC
    krcc = scipy.stats.kendalltau(q_mos_np, q_hat_np)[0]
    
    return (srcc + plcc) / 2, srcc, plcc, krcc # 【修改】返回 krcc

# -------------------------------------------------------------------
# Main Function
# -------------------------------------------------------------------
def main():
    log = get_logger(os.path.join(checkpoint_dir, "train.log"), "log")
    
    # 1. 加载 CPU 模型
    clip_model, _ = clip.load("ViT-B/32", device="cpu", jit=False, download_root="./clip")
    
    # 2. 注入 LoRA
    apply_lora_to_visual(clip_model, r=lora_r)
    
    # 3. 移至 GPU
    model = CustomCLIP_VQA(clip_model, pure_quality_words, n_ctx).to(device)
    temporal_model = TemporalTransformer().to(device)
    
    # 4. 初始解冻状态 (为了 Optimizer 注册)
    # 先全冻住
    for p in model.parameters(): p.requires_grad = False
    
    # 解冻 Prompt ctx (排除 CLIP)
    for n, p in model.prompt_learner.named_parameters():
        if "clip_model" not in n: p.requires_grad = True
            
    # 解冻 Head
    for p in temporal_model.parameters(): p.requires_grad = True
    
    # 解冻 LoRA
    for n, p in model.clip.named_parameters():
        if "lora_" in n: p.requires_grad = True
        
    # 5. 初始化优化器
    optimizer = torch.optim.AdamW(param_groups_lr(model, temporal_model), weight_decay=1e-3)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epoch)
    scaler    = GradScaler()

    # 数据加载
    #train_loader = set_dataset_video_aigc(
    #    "/home/data/zcy/LGVQ/train_prompt.csv", bs, 
    #    "/home/data/zcy/LGVQ/videos", num_workers, preprocess3, train_patch-1, False
    #)
    #val_loader   = set_dataset_video_aigc(
    #    "/home/data/zcy/LGVQ/val_prompt.csv", bs, 
    #    "/home/data/zcy/LGVQ/videos", num_workers, preprocess2, train_patch-1, True
    #)
    train_loader = set_dataset_video_aigc(
        "/home/data/Dataset/train.csv", bs, 
        "/home/data/Dataset", num_workers, preprocess3, train_patch-1, False
    )
    val_loader   = set_dataset_video_aigc(
        "/home/data/Dataset/test.csv", bs, 
        "/home/data/Dataset", num_workers, preprocess2, train_patch-1, True
    )
    #train_loader = set_dataset_video_aigc(
    #    "/home/data/zcy/T2VQA-DB/label_train.csv", bs, 
    #    "/home/data/zcy/T2VQA-DB/T2VQA-DB", num_workers, preprocess3, train_patch-1, False
    #)
    #val_loader   = set_dataset_video_aigc(
    #    "/home/data/zcy/T2VQA-DB/label_val.csv", bs, 
    #    "/home/data/zcy/T2VQA-DB/T2VQA-DB", num_workers, preprocess2, train_patch-1, True
    #)
    #train_loader = set_dataset_video_aigc(
    #    "/home/data/zcy/MQT/label_train.csv", bs, 
    #    "/home/data/zcy/MQT", num_workers, preprocess3, train_patch-1, False
    #)
    #val_loader   = set_dataset_video_aigc(
    #    "/home/data/zcy/MQT/label_val.csv", bs, 
    #    "/home/data/zcy/MQT", num_workers, preprocess2, train_patch-1, True
    #)
   # train_loader = set_dataset_video_aigc(
    #    "/home/data/zcy/GAIA/label_train.csv", bs, 
    #    "/home/data/zcy/GAIA/videos", num_workers, preprocess3, train_patch-1, False
    #)
    #val_loader   = set_dataset_video_aigc(
    #    "/home/data/zcy/GAIA/label_val.csv", bs, 
    #    "/home/data/zcy/GAIA/videos", num_workers, preprocess2, train_patch-1, True
    #)
    #train_loader = set_dataset_video_aigc(
    #    "/home/data/zcy/KoNViD_1k_videos/label_train.csv", bs, 
    #    "/home/data/zcy/KoNViD_1k_videos/KoNViD_1k_videos", num_workers, preprocess3, train_patch-1, False
    #)
    #val_loader   = set_dataset_video_aigc(
    #    "/home/data/zcy/KoNViD_1k_videos/label_val.csv", bs, 
    #    "/home/data/zcy/KoNViD_1k_videos/KoNViD_1k_videos", num_workers, preprocess2, train_patch-1, True
    #)
    #train_loader = set_dataset_video_aigc(
    #    "/home/data/zcy/MOS_Videos/label_train.csv", bs, 
    #    "/home/data/zcy/MOS_Videos", num_workers, preprocess3, train_patch-1, False
    #)
    #val_loader   = set_dataset_video_aigc(
    #    "/home/data/zcy/MOS_Videos/label_val.csv", bs, 
    #    "/home/data/zcy/MOS_Videos", num_workers, preprocess2, train_patch-1, True
    #)
    best = {"score":0}

    for epoch in range(num_epoch):
        
        # ========== 阶段控制逻辑 ==========
        
        # Phase I: Prompt Learning (Epoch 0 ~ 4)
        if epoch < freeze_epochs:
            # 强制冻结 LoRA
            for n, p in model.clip.named_parameters():
                p.requires_grad = False 
                
            # 确保 Prompt & Head 是解冻的
            for n, p in model.prompt_learner.named_parameters():
                if "clip_model" not in n: p.requires_grad = True
            for p in temporal_model.parameters(): p.requires_grad = True
            
            log_and_print(log, f"[Epoch {epoch}] Phase I: Prompt Learning & Head. CLIP (Base+LoRA) Frozen.")
            
        # Phase II: Visual LoRA Fine-tuning (Epoch 5 ~ 30)
        elif epoch == freeze_epochs:
            # 解冻 LoRA，Base 保持冻结
            grad_count = 0
            for n, p in model.clip.named_parameters():
                if "lora_" in n: 
                    p.requires_grad = True
                    grad_count += 1
                else:
                    p.requires_grad = False
            
            # 衰减 Prompt/Head 学习率
            for group in optimizer.param_groups:
                if abs(group["lr"] - prompt_lr) < 1e-8: group["lr"] *= 0.1
                elif abs(group["lr"] - head_lr) < 1e-8: group["lr"] *= 0.1
            
            log_and_print(log, f"[Epoch {epoch}] Phase II Start: Unfreezing {grad_count} LoRA params. Text Encoder Frozen.")

        loss = train_one_epoch(model, temporal_model, optimizer, train_loader, epoch, scaler)
        scheduler.step()
        avg, srcc, plcc, krcc = evaluate(model, temporal_model, val_loader) # 【修改】接收 krcc
        log_and_print(log, f"Epoch {epoch}: loss={loss:.4f}, SRCC={srcc:.4f}, PLCC={plcc:.4f}, KRCC={krcc:.4f}") # 【修改】输出 krcc

        # ========== [修改点] 只保存 LoRA + Prompt + Head ==========
        if avg > best["score"]:
            best.update(dict(score=avg, srcc=srcc, plcc=plcc, krcc=krcc, epoch=epoch)) # 【修改】保存 krcc
            
            # 1. 提取 model 中的轻量级参数
            full_state_dict = model.state_dict()
            lightweight_dict = {
                k: v for k, v in full_state_dict.items() 
                if "prompt_learner.ctx" in k or "lora_" in k
            }
            
            # 2. 保存组合字典
            torch.save({
                "lightweight_state_dict": lightweight_dict,             # 增量参数
                "temporal_model_state_dict": temporal_model.state_dict(), # 时序头
                "lora_config": {"r": lora_r}                         # LoRA 配置
            }, os.path.join(checkpoint_dir, "best_ckpt_light.pt"))
            
            log_and_print(log, "[New Best] Lightweight model saved (LoRA + Prompt + Head).")
        # =========================================================
        
    log_and_print(log, f"Finished. Best @ epoch {best['epoch']} — SRCC {best['srcc']:.4f}, PLCC {best['plcc']:.4f}, KRCC {best['krcc']:.4f}") # 【修改】输出 krcc

if __name__ == "__main__":
    main()