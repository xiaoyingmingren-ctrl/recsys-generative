"""训练样本构造：用户序列 + 语义 ID -> (历史 token 序列, 目标 token 序列)。

滑动窗口增广: 对用户序列 s（长 L），目标依次取 s[t]，t = 1..L-3
（不碰验证目标 s[L-2] 与测试目标 s[L-1]），历史取 s[:t] 的最后 max_hist 个物品。

展平语义 ID 后：
    src    = 历史 token（max_hist * num_levels，右对齐补 PAD）
    tgt_in = [BOS, 目标各级码]
    tgt_out= [目标各级码, EOS]
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from models.tiger import BOS, EOS, PAD, sem_to_tokens

DATASET = os.environ.get("RECSYS_DATASET", "vg")
GEN_DIR = Path(__file__).resolve().parents[1] / "data" / DATASET


def load_artifacts():
    with open(GEN_DIR / "sequences.json", encoding="utf-8") as f:
        seq_data = json.load(f)
    sem_ids = np.load(GEN_DIR / "semantic_ids.npy").astype(np.int64)
    with open(GEN_DIR / "rqvae_stats.json", encoding="utf-8") as f:
        rq_stats = json.load(f)
    return seq_data["seqs"], sem_ids, rq_stats


def build_train_samples(seqs, sem_ids, num_levels: int, codebook_size: int, max_hist: int = 20):
    """返回 (src, tgt_in, tgt_out)，int16 存储省内存。"""
    offset = 3 + np.arange(num_levels) * codebook_size
    win = max_hist * num_levels
    src_list, tgt_in_list, tgt_out_list = [], [], []

    for s in seqs:
        L = len(s)
        if L < 4:
            continue
        toks_flat = (sem_ids[s] + offset).reshape(-1)          # (L*num_levels,)
        P = np.arange(1, L - 2)                                # 目标位置 t
        # 每行需要的源索引窗口（右对齐，越界处补 PAD）
        idx = np.arange(win)[None, :] + (P[:, None] * num_levels - win)
        valid = idx >= 0
        rows = np.where(valid, toks_flat[np.maximum(idx, 0)], PAD)
        src_list.append(rows.astype(np.int16))
        tgt = sem_ids[s][P] + offset                           # (P, num_levels)
        tgt_in_list.append(np.pad(tgt.astype(np.int16), ((0, 0), (1, 0)), constant_values=BOS))
        tgt_out_list.append(np.pad(tgt.astype(np.int16), ((0, 0), (0, 1)), constant_values=EOS))

    src = np.concatenate(src_list)
    tgt_in = np.concatenate(tgt_in_list)
    tgt_out = np.concatenate(tgt_out_list)
    print(f"[dataset] 训练窗口数={len(src)}，src 形状={src.shape}")
    return src, tgt_in, tgt_out


class TigerDataset(Dataset):
    def __init__(self, src, tgt_in, tgt_out):
        self.src, self.tgt_in, self.tgt_out = src, tgt_in, tgt_out

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return (torch.from_numpy(self.src[i].astype(np.int64)),
                torch.from_numpy(self.tgt_in[i].astype(np.int64)),
                torch.from_numpy(self.tgt_out[i].astype(np.int64)))


def eval_rows(seqs, sem_ids, num_levels, codebook_size, max_hist: int, split: str):
    """验证/测试输入。split='val': 目标 s[L-2]、历史 s[:L-2]；'test': 目标 s[L-1]、历史 s[:L-1]。"""
    offset = 3 + np.arange(num_levels) * codebook_size
    rows = []
    drop = 2 if split == "val" else 1
    for s in seqs:
        hist = s[:len(s) - drop][-max_hist:]
        rows.append(((sem_ids[hist] + offset).reshape(-1), s[len(s) - drop]))
    return rows
