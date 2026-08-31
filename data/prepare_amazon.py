"""Amazon Reviews 2023 -> 按时间排序的用户行为序列 + 物品元数据（生成式推荐用）。

输出接口（训练侧直接消费）:
- item_meta.json : {"items": [{"parent_asin":.., "title":.., "store":..,
                                "categories":[..], "features":[..], "description":[..]}, ...]}
                    下标即物品编号 item_idx（0 起连续，按 parent_asin 排序）
- sequences.json : {"user_ids": [...], "seqs": [[item_idx...], ...]}（每用户按时间升序）
- prepare_stats.json : 过滤各阶段的规模统计

处理流程:
    1) (user, item) 去重: 同一用户对同一物品的多次评论只保留时间戳最新的一条
    2) 迭代 k-core: 反复删除评论数 < k 的用户与物品，直到收敛（默认 k=5）
    3) 按时间戳升序组序列，丢弃长度 < MIN_SEQ_LEN 的用户

切分约定（leave-one-out）:
    每用户序列 s（长 n）: s[n-1] 为测试目标，s[n-2] 为验证目标，其余为训练历史。

用法（在 recsys-generative 目录下）:
    python -m data.prepare_amazon                          # 默认 Video_Games -> data/vg/
    python -m data.prepare_amazon --kcore 3 --min-rating 4 # 其他过滤强度
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEWS = ROOT / "data" / "video" / "review_categories" / "Video_Games.jsonl"
DEFAULT_META = ROOT / "data" / "video" / "meta_categories" / "meta_Video_Games.jsonl"


def load_interactions(rev_path: Path, min_rating: float):
    """单遍流式读取评论 -> 去重后的 (user_idx, item_idx, ts) 列表。"""
    user2id, item2id = {}, {}
    latest = {}  # (u, i) -> ts，同用户同物品保留最新
    n_raw = 0
    with open(rev_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["rating"] < min_rating:
                continue
            n_raw += 1
            u = user2id.setdefault(d["user_id"], len(user2id))
            i = item2id.setdefault(d["parent_asin"], len(item2id))
            t = d["timestamp"]
            if (u, i) not in latest or t >= latest[(u, i)]:
                latest[(u, i)] = t
    id2user = {v: k for k, v in user2id.items()}
    id2item = {v: k for k, v in item2id.items()}
    inter = [(u, i, t) for (u, i), t in latest.items()]
    return inter, id2user, id2item, n_raw


def kcore_filter(inter, k: int):
    """迭代删除评论数 < k 的用户与物品，直到收敛。"""
    cur = inter
    while True:
        ucnt, icnt = Counter(), Counter()
        for u, i, _ in cur:
            ucnt[u] += 1
            icnt[i] += 1
        nxt = [(u, i, t) for u, i, t in cur if ucnt[u] >= k and icnt[i] >= k]
        if len(nxt) == len(cur):
            return cur
        cur = nxt


def load_item_meta(meta_path: Path, keep_asins: set):
    """流式读取 meta，只保留 k-core 后的物品；文本截断防止 JSON 过大。"""
    meta = {}
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            asin = d["parent_asin"]
            if asin not in keep_asins:
                continue
            meta[asin] = {
                "parent_asin": asin,
                "title": (d.get("title") or "").strip(),
                "store": (d.get("store") or "").strip(),
                "categories": [str(c) for c in (d.get("categories") or [])][:4],
                "features": [str(x)[:300] for x in (d.get("features") or [])][:8],
                "description": [str(x)[:800] for x in (d.get("description") or [])][:3],
            }
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--dataset", default=os.environ.get("RECSYS_DATASET", "vg"),
                        help="输出目录 data/<dataset>/（与训练侧 RECSYS_DATASET 对应）")
    parser.add_argument("--kcore", type=int, default=5)
    parser.add_argument("--min-rating", type=float, default=0.0,
                        help="只保留 rating >= 该值的评论（0 = 不过滤）")
    parser.add_argument("--min-seq-len", type=int, default=5,
                        help="每用户最少交互数（leave-one-out 需 >=5）")
    args = parser.parse_args()

    out_dir = ROOT / "data" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[prepare] 读取评论 {args.reviews}")
    inter, id2user, id2item, n_raw = load_interactions(args.reviews, args.min_rating)
    n_dedup = len(inter)
    print(f"[prepare] 原始评论 {n_raw:,} 条，去重后 {n_dedup:,} 条，"
          f"耗时 {time.time() - t0:.0f}s")

    inter = kcore_filter(inter, args.kcore)
    ucnt = Counter(u for u, _, _ in inter)
    inter = [(u, i, t) for u, i, t in inter if ucnt[u] >= args.min_seq_len]
    print(f"[prepare] {args.kcore}-core + 序列长度 >= {args.min_seq_len} 后 "
          f"剩 {len(inter):,} 条交互")

    inter.sort(key=lambda x: (x[0], x[2]))  # 按用户、时间升序（稳定排序）

    # 组序列 + 物品重编号（按 parent_asin 排序，保证确定性）
    used_asins = sorted({id2item[i] for _, i, _ in inter})
    new_idx = {a: j for j, a in enumerate(used_asins)}
    seqs, user_ids, cur, cur_u = [], [], [], None
    for u, i, _ in inter:
        if u != cur_u:
            if cur:
                seqs.append(cur)
                user_ids.append(id2user[cur_u])
            cur_u, cur = u, []
        cur.append(new_idx[id2item[i]])
    if cur:
        seqs.append(cur)
        user_ids.append(id2user[cur_u])

    meta = load_item_meta(args.meta, set(used_asins))
    missing = [a for a in used_asins if a not in meta]
    assert not missing, f"{len(missing)} 个物品在 meta 中缺失，如 {missing[:3]}"

    # 校验：索引范围 / 最小长度 / 时间戳单调
    assert all(len(s) >= args.min_seq_len for s in seqs)
    assert all(0 <= x < len(used_asins) for s in seqs for x in s)

    lens = np.asarray([len(s) for s in seqs])
    with open(out_dir / "item_meta.json", "w", encoding="utf-8") as f:
        json.dump({"items": [meta[a] for a in used_asins]}, f, ensure_ascii=False)
    with open(out_dir / "sequences.json", "w", encoding="utf-8") as f:
        json.dump({"user_ids": user_ids, "seqs": seqs}, f)
    stats = {
        "dataset": args.dataset,
        "reviews_path": str(args.reviews),
        "min_rating": args.min_rating,
        "kcore": args.kcore,
        "min_seq_len": args.min_seq_len,
        "n_raw_reviews": n_raw,
        "n_after_dedup": n_dedup,
        "n_interactions": len(inter),
        "n_users": len(seqs),
        "n_items": len(used_asins),
        "seq_len_mean": round(float(lens.mean()), 1),
        "seq_len_median": float(np.median(lens)),
        "seq_len_max": int(lens.max()),
    }
    with open(out_dir / "prepare_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[prepare] 用户数={len(seqs):,} 物品数={len(used_asins):,} "
          f"交互数={len(inter):,}")
    print(f"[prepare] 序列长度 min/mean/median/max="
          f"{lens.min()}/{lens.mean():.1f}/{np.median(lens):.0f}/{lens.max()}")
    print(f"[prepare] 已写入 {out_dir}，总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
