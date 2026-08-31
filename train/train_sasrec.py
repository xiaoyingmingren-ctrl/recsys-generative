"""SASRec 基线训练（与 TIGER 同数据、同切分、同评估协议）。

- 样本: 与 TIGER 相同的滑动窗口（历史 -> 下一物品），保证公平对比
- 目标: 全物品 softmax 交叉熵
- 评估: Recall@K / NDCG@10（全量排序）

数据/结果目录: data/$RECSYS_DATASET 与 results/$RECSYS_DATASET（默认 vg = Amazon Video_Games），
用法: python -m train.train_sasrec --epochs 32 --batch-size 4096 --device cuda
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.sasrec import SASRec
from train.evaluate import popularity_baseline
from train.dataset import load_artifacts

SEED = 42
DATASET = os.environ.get("RECSYS_DATASET", "vg")
RESULT_DIR = Path(__file__).resolve().parents[1] / "results" / DATASET


def build_sas_samples(seqs, max_hist=20):
    """与 TIGER 相同的窗口：目标 s[t] (t=1..L-3)，历史取最后 max_hist 个。"""
    src_list, tgt_list = [], []
    for s in seqs:
        L = len(s)
        if L < 4:
            continue
        arr = np.asarray(s, dtype=np.int64) + 1  # 0 留给 PAD
        for t in range(1, L - 2):
            hist = arr[max(0, t - max_hist):t]
            row = np.zeros(max_hist, dtype=np.int64)
            row[-len(hist):] = hist
            src_list.append(row)
            tgt_list.append(s[t])  # CE 目标用 0 起物品索引（输出列已对应物品索引）
    return np.asarray(src_list), np.asarray(tgt_list)


def eval_sasrec(model, seqs, max_hist, split, ks=(1, 5, 10, 20), device="cpu"):
    """逐用户全量打分排序，算 Recall@K / NDCG@10。"""
    drop = 2 if split == "val" else 1
    hits = {f"Recall@{k}": 0.0 for k in ks}
    ndcg10 = 0.0
    model.eval()
    with torch.no_grad():
        for s in seqs:
            hist = np.asarray(s[:len(s) - drop][-max_hist:], dtype=np.int64) + 1
            row = np.zeros(max_hist, dtype=np.int64)
            row[-len(hist):] = hist
            scores = model(torch.from_numpy(row).unsqueeze(0).to(device)).squeeze(0)
            target = s[len(s) - drop]
            # 排除历史物品（与 TIGER 的 trie 约束一样，历史物品不可作为推荐目标）
            hist_set = set(int(x) - 1 for x in hist)
            masked = scores.clone()
            masked[list(hist_set)] = float("-inf")
            rank = int((masked > masked[target]).sum().item()) + 1
            for k in ks:
                if rank <= k:
                    hits[f"Recall@{k}"] += 1
            if rank <= 10:
                ndcg10 += 1.0 / np.log2(rank + 1)
    n = len(seqs)
    metrics = {k: v / n for k, v in hits.items()}
    metrics["NDCG@10"] = ndcg10 / n
    metrics["n_users"] = n
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-hist", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    device = torch.device(args.device)

    seqs, _, _ = load_artifacts()
    src, tgt = build_sas_samples(seqs, args.max_hist)
    print(f"[sasrec] 样本数={len(src)}")

    model = SASRec(_n_items(seqs), max_len=args.max_hist).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[sasrec] 参数量={n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()
    best_r10 = -1.0
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    n = len(src)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        perm = np.random.permutation(n)
        for i in range(0, n - args.batch_size, args.batch_size):
            b = perm[i:i + args.batch_size]
            seq_batch = torch.from_numpy(src[b]).to(device)
            tgt_batch = torch.from_numpy(tgt[b]).to(device)
            logits = model(seq_batch)
            loss = ce(logits, tgt_batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        m = eval_sasrec(model, seqs, args.max_hist, "val", device=device)
        print(f"[sasrec] epoch={epoch} loss={np.mean(losses):.4f} "
              f"val Recall@10={m['Recall@10']:.4f} 耗时{time.time() - t0:.0f}s")
        if m["Recall@10"] > best_r10:
            best_r10 = m["Recall@10"]
            torch.save(model.state_dict(), RESULT_DIR / "sasrec_best.pt")

    model.load_state_dict(torch.load(RESULT_DIR / "sasrec_best.pt", map_location=device))
    test_m = eval_sasrec(model, seqs, args.max_hist, "test", device=device)
    print(f"[sasrec] 测试集: { {k: round(v, 4) for k, v in test_m.items()} }")
    with open(RESULT_DIR / "sasrec_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"sasrec_test": test_m, "args": vars(args)}, f, ensure_ascii=False, indent=2)


def _n_items(seqs):
    return max(max(s) for s in seqs) + 1


if __name__ == "__main__":
    main()
