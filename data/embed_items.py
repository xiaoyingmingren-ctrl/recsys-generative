"""物品文本 -> 语义向量（sentence-transformers，CPU 即可）。

item_meta.json 的文本模板（Amazon）:
    "<标题>. Brand: <店铺>. Categories: <类目>. Features: <要点>. <描述>"

数据目录由环境变量 RECSYS_DATASET 决定（默认 vg = Amazon Video_Games），
与 prepare_amazon.py / 训练脚本共用同一约定。

默认模型 all-MiniLM-L6-v2（384 维）。默认走 hf-mirror 镜像下载；
若本机已有缓存或离线包，可用 --model 指定本地路径。

输出: <data/$RECSYS_DATASET>/item_text_emb.npy  (N_items, emb_dim) float32，已 L2 归一化
"""
import argparse
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

DATASET = os.environ.get("RECSYS_DATASET", "vg")
GEN_DIR = Path(__file__).resolve().parents[1] / "data" / DATASET


def build_text(it: dict) -> str:
    parts = [it.get("title", "")]
    if it.get("store"):
        parts.append(f"Brand: {it['store']}")
    if it.get("categories"):
        parts.append("Categories: " + ", ".join(it["categories"]))
    if it.get("features"):
        parts.append("Features: " + "; ".join(it["features"]))
    if it.get("description"):
        parts.append(" ".join(it["description"]))
    return ". ".join(p for p in parts if p).strip()[:1500]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    import json
    from sentence_transformers import SentenceTransformer

    with open(GEN_DIR / "item_meta.json", encoding="utf-8") as f:
        items = json.load(f)["items"]
    texts = [build_text(it) for it in items]
    print(f"[embed] 数据目录={GEN_DIR} 物品数={len(texts)}，示例: {texts[0][:120]!r}")

    model = SentenceTransformer(args.model, device="cpu")
    emb = model.encode(texts, batch_size=64, show_progress_bar=True,
                       normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)

    np.save(GEN_DIR / "item_text_emb.npy", emb)
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1)
    print(f"[embed] 维度={emb.shape}，最近邻平均余弦相似度={sim.max(axis=1).mean():.4f}，已保存")


if __name__ == "__main__":
    main()
