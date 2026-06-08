import os
import torch
import functools
import pandas as pd
import torch.nn.functional as F
from torch.utils.data import Dataset
from PIL import Image


import subprocess
import tempfile
import os

def extract_frames(video_path, num_frames=5):
    """用 ffmpeg + PIL 从视频均匀抽帧"""
    # 1️⃣ 获取视频总帧数
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=nb_read_frames",
        "-of", "default=nokey=1:noprint_wrappers=1", video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    frame_count = int(result.stdout.strip())
    if frame_count == 0:
        raise ValueError(f"Video {video_path} contains 0 frames!")

    # 2️⃣ 计算需要抽取的帧索引
    frame_indices = torch.linspace(0, frame_count - 1, steps=num_frames).long().tolist()

    # 3️⃣ 临时保存抽出的帧
    frames = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, idx in enumerate(frame_indices):
            out_path = os.path.join(tmpdir, f"{i}.png")
            cmd = [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", f"select=eq(n\,{idx})",
                "-vframes", "1", out_path
            ]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            img = Image.open(out_path).convert("RGB")
            frames.append(img)
    return frames

class AIGCVideoDataset(Dataset):
    """
    视频版 AIGC 数据集：
    - csv_file: CSV 文件路径，格式为 [video_name, prompt, MOS]
    - video_dir: 视频文件夹
    - 每个视频平均抽取 10 帧
    - 每帧提取 num_patch 个 patch + 全帧
    """
    def __init__(self, csv_file, video_dir, preprocess, num_patch, test, num_frames=5, blind=False):
        self.data = pd.read_csv(csv_file, sep=',', header=None)
        self.data = self.data.iloc[1:]
        print('%d video entries loaded from CSV!' % self.__len__())

        self.video_dir = video_dir
        self.preprocess = preprocess
        self.num_patch = num_patch
        self.num_frames = num_frames
        self.test = test
        self.blind = blind

    def __getitem__(self, index):
        video_name = self.data.iloc[index, 0]
        video_path = os.path.join(self.video_dir, video_name)
        #print(">> DEBUG video_path =", repr(video_path))
        # 1️⃣ 抽帧
        frames = extract_frames(video_path, num_frames=self.num_frames)

        # 2️⃣ MOS 与 prompt
        prompt = self.data.iloc[index, 0]
        if self.blind:
            mos = 0.0
        else:
        # 改这行来改变MOS对应的列！
            mos = float(self.data.iloc[index, 1])

        # 3️⃣ 每帧做预处理 + patch 提取
        all_frame_patches = []
        n_channels, kernel_h, kernel_w = 3, 224, 224

        for frame in frames:
            I = self.preprocess(frame)
            I = I.unsqueeze(0)

            step = 48 if (I.size(2) >= 1024 or I.size(3) >= 1024) else 32

            patches = I.unfold(2, kernel_h, step).unfold(3, kernel_w, step)
            patches = patches.permute(2, 3, 0, 1, 4, 5).reshape(-1, n_channels, kernel_h, kernel_w)

            # 随机或均匀选 patch
            if self.test:
                sel_step = max(1, patches.size(0) // self.num_patch)
                sel = torch.arange(0, patches.size(0), sel_step)[:self.num_patch]
            else:
                sel = torch.randint(low=0, high=patches.size(0), size=(self.num_patch,))

            patches = patches[sel, ...]

            # 加上整帧缩放图
            I_resized = F.interpolate(I, size=(kernel_h, kernel_w), mode='bilinear', align_corners=False)
            patches = torch.cat([patches, I_resized], dim=0)
            all_frame_patches.append(patches)

        # 堆叠为 [num_frames, num_patch+1, 3, 224, 224]
        video_tensor = torch.stack(all_frame_patches, dim=0)

        model_name = video_name.split('_')[0]
        prompt_name = model_name + ' ' + prompt

        sample = {
            'I': video_tensor,
            'mos': mos,
            'prompt': prompt,
            'prompt_name': prompt_name,
            'video_name': video_name
        }
        return sample

    def __len__(self):
        return len(self.data.index)

