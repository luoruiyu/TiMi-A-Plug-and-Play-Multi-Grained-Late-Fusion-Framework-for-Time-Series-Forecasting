"""Data loader with time features and optional dynamic text conditioning."""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

TEXT_DIM = 1024  # BGE embedding dimension

# 数据集起始日期（根据论文时间范围）
START_DATES = {
    "Agriculture": "1983-01-01",
    "Climate": "1983-01-01",
    "Economy": "1989-01-01",
    "Energy": "1996-01-01",
    "Health_US": "1997-01-01",
    "Environment": "1982-01-01",
    "Security": "1999-01-01",
    "SocialGood": "1950-01-01",
    "Traffic": "1980-01-01",
}

FREQ = {"Agriculture":"monthly","Climate":"monthly","Economy":"monthly",
        "Energy":"weekly","Health_US":"weekly","Environment":"daily",
        "Security":"monthly","SocialGood":"monthly","Traffic":"monthly"}

# 频率映射 (monthly -> MS, weekly -> W, daily -> D)
FREQ_MAP = {
    "monthly": "MS",
    "weekly": "W",
    "daily": "D",
}


class TiMiDataset(Dataset):
    def __init__(self, data_dir, dataset, horizon, split="train", val_ratio=0.15):
        load_split = "train" if split in ["train", "val"] else "test"
        npz_path = os.path.join(data_dir, load_split, dataset, f"H{horizon}.npz")
        d = np.load(npz_path)
        # 全部保留在 CPU
        x_all = torch.FloatTensor(d["x"])
        y_all = torch.FloatTensor(d["y"])
        time_x_all = torch.FloatTensor(d["x_time"])   # (N, L, 6)
        # 不需要 y_time

        emb_path = os.path.join(data_dir, "embeddings", dataset, f"H{horizon}",
                                f"{load_split}_emb.npy")
        if os.path.exists(emb_path):
            emb_all = torch.FloatTensor(np.load(emb_path))
            if emb_all.dim() == 1:
                emb_all = emb_all.unsqueeze(0)
        else:
            emb_all = torch.zeros(len(x_all), TEXT_DIM)

        if split == "train":
            split_idx = int(len(x_all) * (1 - val_ratio))
            self.x = x_all[:split_idx]
            self.y = y_all[:split_idx]
            self.text_emb = emb_all[:split_idx]
            self.time_x = time_x_all[:split_idx]
        elif split == "val":
            split_idx = int(len(x_all) * (1 - val_ratio))
            self.x = x_all[split_idx:]
            self.y = y_all[split_idx:]
            self.text_emb = emb_all[split_idx:]
            self.time_x = time_x_all[split_idx:]
        else:
            self.x = x_all
            self.y = y_all
            self.text_emb = emb_all
            self.time_x = time_x_all

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x_norm = self.x[i]          # (L,)
        y_g = self.y[i]             # (H,)
        text_emb = self.text_emb[i] # (D,)
        time_x = self.time_x[i]     # (L, 6)
        x_with_time = torch.cat([x_norm.unsqueeze(-1), time_x], dim=-1)
        return x_with_time, y_g, text_emb


class PatchTSTDataset(Dataset):
    def __init__(self, data_dir, dataset, horizon, split="train", val_ratio=0.15):
        load_split = "train" if split in ["train", "val"] else "test"
        npz_path = os.path.join(data_dir, load_split, dataset, f"H{horizon}.npz")
        d = np.load(npz_path)
        x_all = torch.FloatTensor(d["x"])
        y_all = torch.FloatTensor(d["y"])
        time_x_all = torch.FloatTensor(d["x_time"])

        if split == "train":
            split_idx = int(len(x_all) * (1 - val_ratio))
            self.x = x_all[:split_idx]
            self.y = y_all[:split_idx]
            self.time_x = time_x_all[:split_idx]
        elif split == "val":
            split_idx = int(len(x_all) * (1 - val_ratio))
            self.x = x_all[split_idx:]
            self.y = y_all[split_idx:]
            self.time_x = time_x_all[split_idx:]
        else:
            self.x = x_all
            self.y = y_all
            self.time_x = time_x_all

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x_with_time = torch.cat([self.x[i].unsqueeze(-1), self.time_x[i]], dim=-1)
        return x_with_time, self.y[i]