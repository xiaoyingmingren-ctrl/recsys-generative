"""约束 beam search 推理与 Recall/NDCG 评估。

- 前缀树（trie）约束解码：每步只允许扩展合法语义 ID 的下一级码，
  保证生成的语义 ID 一定对应真实物品（TIGER 原文做法）。
- 碰撞处理：同一语义 ID 对应多个物品时映射为训练流行度最高的物品，
  其余物品视为不可达（碰撞率在 rqvae_stats.json 单独上报）。
- 指标：Recall@K（K=1/5/10/20）、NDCG@10，全量物品集上排序（无负采样）。
"""
import math

import numpy as np
import torch

from models.tiger import BOS, PAD
from train.dataset import eval_rows


class SemanticIndex:
    """语义 ID 前缀树 + 语义ID->物品 映射 + 训练集流行度。"""

    def __init__(self, sem_ids: np.ndarray, train_seqs: list):
        self.sem_ids = sem_ids
        pop = np.zeros(len(sem_ids), dtype=np.int64)
        for s in train_seqs:
            for it in s[:-2]:  # 流行度只用训练前缀，避免用到验证/测试目标
                pop[it] += 1
        self.pop = pop

        self.trie: dict = {}
        self.sem2item: dict = {}
        for it, row in enumerate(sem_ids):
            node = self.trie
            for c in row:
                node = node.setdefault(int(c), {})
            key = tuple(int(c) for c in row)
            cur = self.sem2item.get(key)
            if cur is None or pop[it] > pop[cur]:
                self.sem2item[key] = it

    def children(self, prefix: list) -> list:
        node = self.trie
        for c in prefix:
            node = node.get(int(c))
            if node is None:
                return []
        return list(node.keys())


@torch.no_grad()
def beam_search(model, src_tokens: np.ndarray, index: SemanticIndex,
                num_levels: int, codebook_size: int, beam_size: int = 20) -> list:
    """单用户 beam search，返回按分数降序的物品列表。"""
    model.eval()
    device = next(model.parameters()).device
    src = torch.from_numpy(src_tokens.astype(np.int64)).unsqueeze(0).to(device)
    pad_mask = src.eq(PAD)
    memory = model.encode(src, pad_mask)

    beams = [(0.0, [])]  # (累计 log prob, 语义 ID 前缀)
    for step in range(num_levels):
        tgt = torch.tensor([[BOS] + [3 + i * codebook_size + c for i, c in enumerate(p)]
                            for _, p in beams], dtype=torch.long, device=device)
        logits = model.decode_step(tgt, memory, pad_mask)          # (B, vocab)
        logp = torch.log_softmax(logits, dim=-1).cpu().numpy()
        candidates = []
        for bi, (score, prefix) in enumerate(beams):
            for code in index.children(prefix):
                token = 3 + step * codebook_size + code
                candidates.append((score + float(logp[bi, token]), prefix + [code]))
        candidates.sort(key=lambda x: -x[0])
        beams = candidates[:beam_size]

    results, seen = [], set()
    for score, prefix in sorted(beams, key=lambda x: -x[0]):
        item = index.sem2item.get(tuple(prefix))
        if item is not None and item not in seen:
            seen.add(item)
            results.append(item)
    return results


def rank_metrics(model, seqs, sem_ids, index, num_levels, codebook_size, max_hist,
                 split: str, ks=(1, 5, 10, 20), beam_size: int = 20,
                 users: list = None) -> dict:
    rows = eval_rows(seqs, sem_ids, num_levels, codebook_size, max_hist, split)
    if users is not None:  # 子集快速验证
        rows = [rows[i] for i in users]
    hits = {f"Recall@{k}": 0.0 for k in ks}
    ndcg10 = 0.0
    for toks, target in rows:
        items = beam_search(model, toks, index, num_levels, codebook_size, beam_size)
        rank = items.index(target) + 1 if target in items else None
        for k in ks:
            if rank is not None and rank <= k:
                hits[f"Recall@{k}"] += 1
        if rank is not None and rank <= 10:
            ndcg10 += 1.0 / math.log2(rank + 1)
    n = len(rows)
    metrics = {k: v / n for k, v in hits.items()}
    metrics["NDCG@10"] = ndcg10 / n
    metrics["n_users"] = n
    return metrics


def popularity_baseline(seqs, index, split: str, ks=(1, 5, 10, 20)) -> dict:
    """流行度基线：按训练流行度降序给所有用户同一张榜单。"""
    drop = 2 if split == "val" else 1
    ranking = np.argsort(-index.pop)
    rank_of = np.empty(len(ranking), dtype=np.int64)
    rank_of[ranking] = np.arange(1, len(ranking) + 1)

    hits = {f"Recall@{k}": 0.0 for k in ks}
    ndcg10 = 0.0
    for s in seqs:
        r = int(rank_of[s[len(s) - drop]])
        for k in ks:
            if r <= k:
                hits[f"Recall@{k}"] += 1
        if r <= 10:
            ndcg10 += 1.0 / math.log2(r + 1)
    n = len(seqs)
    metrics = {k: v / n for k, v in hits.items()}
    metrics["NDCG@10"] = ndcg10 / n
    metrics["n_users"] = n
    return metrics
