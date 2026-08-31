"""TIGER 训练入口。

用法（在 recsys-generative 目录下）:
    python -m train.train_tiger --epochs 32 --batch-size 4096 --device cuda --eval-users 2000

训练: 滑动窗口样本，教师强制交叉熵（目标语义 ID 逐级 + EOS）。
验证: 每 eval-steps 步用 beam search 在用户子集上算 Recall@10，保存最优模型。
数据/结果目录: data/$RECSYS_DATASET 与 results/$RECSYS_DATASET（默认 vg = Amazon Video_Games）。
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
from torch.utils.data import DataLoader

from models.tiger import TIGER, vocab_size
from train.dataset import TigerDataset, build_train_samples, load_artifacts
from train.evaluate import SemanticIndex, popularity_baseline, rank_metrics

SEED = 42
DATASET = os.environ.get("RECSYS_DATASET", "vg")
RESULT_DIR = Path(__file__).resolve().parents[1] / "results" / DATASET


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-enc", type=int, default=2)
    p.add_argument("--n-dec", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-hist", type=int, default=20)
    p.add_argument("--beam", type=int, default=20)
    p.add_argument("--eval-steps", type=int, default=1000)
    p.add_argument("--eval-users", type=int, default=300, help="训练中验证用的用户子集大小")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tag", default="")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    device = torch.device(args.device)
    print(f"[tiger] device={device}")

    seqs, sem_ids, rq_stats = load_artifacts()
    num_levels, cb = rq_stats["num_levels"], rq_stats["codebook_size"]

    src, tgt_in, tgt_out = build_train_samples(
        seqs, sem_ids, num_levels, cb, args.max_hist)
    loader = DataLoader(TigerDataset(src, tgt_in, tgt_out), batch_size=args.batch_size,
                        shuffle=True, drop_last=True)

    model = TIGER(vocab_size(num_levels, cb), args.d_model, args.n_enc, args.n_dec,
                  args.heads, args.ff, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[tiger] 词表={vocab_size(num_levels, cb)}，参数量={n_params:,}")

    index = SemanticIndex(sem_ids, seqs)
    val_users = list(range(0, len(seqs), max(1, len(seqs) // args.eval_users)))[:args.eval_users]

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    best_r10, global_step = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for bi, (b_src, b_tin, b_tout) in enumerate(loader):
            b_src, b_tin, b_tout = b_src.to(device), b_tin.to(device), b_tout.to(device)
            logits = model(b_src, b_src.eq(0), b_tin)
            loss = ce(logits.reshape(-1, logits.size(-1)), b_tout.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
            global_step += 1

            if bi > 0 and bi % args.eval_steps == 0:
                m = rank_metrics(model, seqs, sem_ids, index, num_levels, cb,
                                 args.max_hist, "val", beam_size=args.beam, users=val_users)
                model.train()
                print(f"[tiger] epoch={epoch} step={global_step} loss={np.mean(losses[-args.eval_steps:]):.4f} "
                      f"val Recall@10={m['Recall@10']:.4f}")
                if m["Recall@10"] > best_r10:
                    best_r10 = m["Recall@10"]
                    torch.save(model.state_dict(), RESULT_DIR / "best.pt")

        print(f"[tiger] epoch={epoch} 完成，耗时 {time.time() - t0:.0f}s，"
              f"train loss={np.mean(losses):.4f}")
        m = rank_metrics(model, seqs, sem_ids, index, num_levels, cb,
                         args.max_hist, "val", beam_size=args.beam, users=val_users)
        model.train()
        print(f"[tiger] epoch={epoch} val Recall@10={m['Recall@10']:.4f} "
              f"NDCG@10={m['NDCG@10']:.4f}")
        if m["Recall@10"] > best_r10:
            best_r10 = m["Recall@10"]
            torch.save(model.state_dict(), RESULT_DIR / "best.pt")

    # 最终测试评估（最优 checkpoint）
    model.load_state_dict(torch.load(RESULT_DIR / "best.pt", map_location=device))
    test_m = rank_metrics(model, seqs, sem_ids, index, num_levels, cb,
                          args.max_hist, "test", beam_size=args.beam)
    pop_m = popularity_baseline(seqs, index, "test")
    print(f"[tiger] 测试集: { {k: round(v, 4) for k, v in test_m.items()} }")
    print(f"[tiger] 流行度基线: { {k: round(v, 4) for k, v in pop_m.items()} }")

    tag = f"_{args.tag}" if args.tag else ""
    out = RESULT_DIR / f"metrics{tag}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"tiger_test": test_m, "popularity_test": pop_m, "args": vars(args)},
                  f, ensure_ascii=False, indent=2)
    print(f"[tiger] 指标已保存: {out}")


if __name__ == "__main__":
    main()
