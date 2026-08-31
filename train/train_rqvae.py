"""训练 RQ-VAE：物品文本向量 -> 语义 ID。

输出（data/$RECSYS_DATASET/，默认 data/vg/）:
- semantic_ids.npy  (N_items, num_levels) int16
- rqvae_stats.json  碰撞率 / 重构误差 / 各级码本使用率

用法:
    python -m train.train_rqvae --epochs 400 --num-levels 4
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from models.rqvae import RQVAE

DATASET = os.environ.get("RECSYS_DATASET", "vg")
GEN_DIR = Path(__file__).resolve().parents[1] / "data" / DATASET
SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--num-levels", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    emb = torch.from_numpy(np.load(GEN_DIR / "item_text_emb.npy")).float()
    n_items = emb.size(0)
    print(f"[rqvae] 物品数={n_items} 输入维度={emb.shape[1]}")

    model = RQVAE(input_dim=emb.shape[1], latent_dim=args.latent_dim,
                  num_levels=args.num_levels, codebook_size=args.codebook_size)
    model.init_codebooks(emb)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n_items)
        losses = []
        for i in range(0, n_items, args.batch_size):
            batch = emb[perm[i:i + args.batch_size]]
            loss, parts, _ = model(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if epoch % 50 == 0 or epoch == 1:
            print(f"[rqvae] epoch={epoch} loss={np.mean(losses):.5f}")

    model.eval()
    with torch.no_grad():
        sem_ids = model.encode(emb).numpy().astype(np.int16)
        quantized_sum = torch.zeros(n_items, args.latent_dim)
        for i in range(args.num_levels):
            codes = torch.from_numpy(sem_ids[:, i].astype(np.long))
            quantized_sum += model.quantizers[i].codebook[codes]
        recon = model.decoder(quantized_sum)
        cos = torch.nn.functional.cosine_similarity(recon, emb, dim=1).mean().item()

    # 统计
    unique_rows = np.unique(sem_ids, axis=0)
    n_collision = n_items - len(unique_rows)
    usage = [len(np.unique(sem_ids[:, i])) for i in range(args.num_levels)]

    np.save(GEN_DIR / "semantic_ids.npy", sem_ids)
    stats = {
        "n_items": int(n_items),
        "num_levels": args.num_levels,
        "codebook_size": args.codebook_size,
        "n_collisions": int(n_collision),
        "collision_rate": round(n_collision / n_items, 4),
        "distinct_level_usage": [int(u) for u in usage],
        "recon_cosine": round(cos, 4),
    }
    with open(GEN_DIR / "rqvae_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[rqvae] 语义ID已保存。碰撞 {n_collision}/{n_items}"
          f"（{stats['collision_rate']:.2%}），重构余弦 {cos:.4f}，"
          f"各级不同码数 {usage}")
    torch.save(model.state_dict(), GEN_DIR / "rqvae.pt")


if __name__ == "__main__":
    main()
