# TIGER 生成式推荐复现（Amazon Reviews 2023 · Video_Games）

复现 Google 2022 论文 *Recommender Systems with Generative Retrieval*（TIGER）的核心思想：
**把"从物品库里检索"重新表述为"自回归生成物品的语义 ID"**。与判别式召回（双塔/SASRec）
的根本区别在于：模型输出的是物品本身的离散编码，天然支持端到端生成 + 约束解码。

## 管线

```
离线语义 ID（data/）
  物品元数据（标题/品牌/类目/要点/描述）
                    │
                    ┼──sentence-transformers all-MiniLM-L6-v2──> 384 维语义向量（L2 归一化）
                    │
                    ┼──RQ-VAE（4 级 × 256 码残差量化）──> 语义 ID (c1, c2, c3, c4)
                    │    · KMeans 初始化 + EMA 码本 + 死码重启，防码本坍塌
                    │    · 碰撞率 4.82%，各级码本使用 [183,193,204,228]/256
                    ▼
训练（train/train_tiger.py）
  用户历史 [物品A的语义ID | 物品B的语义ID | ...]（20 物品 × 4 token）
                    │  Transformer 编码器
                    ▼
  自回归生成下一物品语义 ID（教师强制，CE on 4 码 + EOS）
  · 词表 1027 = 3 特殊符 + 4 级 × 256 码（不同级别码不共享 token）

推理（train/evaluate.py）
  前缀树（trie）约束 beam search ──每步只扩展合法语义 ID──> 必然落回真实物品
  · 碰撞处理：同一语义 ID 取训练流行度最高的物品
```

## 数据

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) 的 Video_Games 类目。
原始文件（不入库）放到：

```
data/video/review_categories/Video_Games.jsonl        # 评论（约 2.5G）
data/video/meta_categories/meta_Video_Games.jsonl     # 物品元数据
```

预处理逻辑（`data/prepare_amazon.py`）：同一用户对同一物品的重复评论保留最新一条
（原始 462 万条评论，去重后 456 万）-> 迭代 5-core（用户与物品评论数均 >=5）->
按时间戳升序组序列，丢弃长度 < 5 的用户。

| 指标 | 数值 |
|---|---|
| 用户数 | 94,762 |
| 物品数 | 25,612 |
| 交互数 | 814,586 |
| 平均序列长度 | 8.6 |

统计原始文件：`results/vg/prepare_stats.json`。

## 切分与评估协议

- **Leave-one-out**：每用户按时间排序，最后 1 个物品 = 测试，倒数第 2 = 验证；
  训练用滑动窗口增广，目标只取倒数第 3 个及更早。
- **指标**：Recall@{1,5,10,20}、NDCG@10，全量物品排序（无负采样），全用户平均。
- **对比**：TIGER（生成式）vs SASRec 风格 Transformer（判别式，同数据同窗口同超参规模）
  vs 流行度基线。

## 结果

测试集（leave-one-out，全量 25,612 物品排序，94,762 用户平均，RTX 4080）。
两个模型都训到收敛（32 epochs，验证集选最优 checkpoint；8 epochs 时两者都未收敛，
TIGER 的 R@10 只到 0.0405、SASRec 只到 0.0206）：

| 模型 | Recall@1 | Recall@5 | Recall@10 | Recall@20 | NDCG@10 |
|---|---|---|---|---|---|
| 流行度 | 0.0046 | 0.0137 | 0.0245 | 0.0378 | 0.0124 |
| SASRec（判别式，32ep） | 0.0067 | 0.0250 | 0.0403 | 0.0628 | 0.0207 |
| **TIGER（生成式，32ep，4 级语义 ID）** | **0.0090** | **0.0315** | **0.0511** | **0.0771** | **0.0265** |

- TIGER 的 Recall@10 是流行度基线的 **2.1 倍**、收敛 SASRec 的 **1.27 倍**，NDCG@10 为 1.28 倍。
- 指标原始文件：`results/vg/`（`metrics.json`、`sasrec_metrics.json`；
  8 epochs 中间结果亦备份在同目录）。
- 训练配置：32 epochs、batch 4096、beam 20、d_model 128、Adam lr=1e-3、单卡。

## 复现

```bash
pip install -r requirements.txt

python -m data.prepare_amazon                                              # 原始评论 -> 用户序列
python -m data.embed_items                                                 # 物品文本 -> 384 维向量（CPU）
python -m train.train_rqvae --epochs 400 --num-levels 4                    # RQ-VAE -> 语义 ID + 碰撞统计
python -m train.train_tiger --epochs 32 --batch-size 4096 --device cuda --eval-users 2000
python -m train.train_sasrec --epochs 32 --batch-size 4096 --device cuda   # 判别式基线
```

- `embed_items` 默认走 hf-mirror 镜像下载 all-MiniLM-L6-v2；若本机已有缓存或离线包，
  可用 `--model` 指定本地路径。
- 换其他类目：把评论/meta 路径传给 `--reviews/--meta`，并用 `RECSYS_DATASET`
  环境变量（或 `--dataset`）指定不同的数据/结果目录（默认 `vg`），互不覆盖。
  预处理参数可调 `--kcore`(默认 5)、`--min-rating`(默认不过滤)、`--min-seq-len`(默认 5)。

## 两个关键工程问题

1. **语义 ID 需要 4 级**：Amazon 存在同款变体（同游戏不同平台/版本的 ASIN 文本几乎一样），
   3 级码本碰撞率 12.74%，即 12.7% 的物品对生成式模型不可达、直接压死 Recall 上限。
   加第 4 级后降到 4.82%（其中约 1.3% 是文本完全相同的不可约重复），实际测试目标不可达
   占 2.98%，Recall 理论上限 97%。3 级结果备份在 `results/vg/rqvae_3lv/`。
   词表随之变为 3 + 4×256 = 1027，训练侧按 `rqvae_stats.json` 的 num_levels 自动适配。
2. **训练轮数要够**：8 epochs 时 SASRec 验证集还在爬升、TIGER 的小样本验证（300 用户）
   噪声大到掩盖了欠训练。32 epochs + 2000 用户验证子集后两者收敛，TIGER 从 0.0405 提到
   0.0511。判别式（SASRec 逐 epoch 全量用户验证）与生成式（TIGER 子采样验证）的验证
   成本差异是公平对比时容易踩的坑。

## 关键实现细节（面试考点）

1. **RQ-VAE 残差量化**：第 1 级码刻画粗粒度语义簇（类目大类），后面逐级细化；
   直通估计让 encoder 梯度穿过量化，codebook 用 EMA 更新（不走 Adam）。
2. **码本坍塌**：少量码被反复选中、其余死亡。解法 = KMeans 初始化 + 死码重启
   （使用率过低的码位重置为随机样本向量），本项目码本利用率 >70%。
3. **约束解码**：beam search 每步只允许扩展 trie 里存在的下一级码，
   生成的语义 ID 一定对应真实物品，这是生成式检索落地的关键工程细节。
4. **语义 ID 碰撞**：不同物品可能量化到同一码序列。碰撞率 4.82%，
   处理方式是取训练流行度最高的物品；论文中的替代方案是碰撞物品追加一级码。
5. **词表设计**：`token = 3 + level × 256 + code`，不同级别的码是不同 token，
   模型能显式学到"解码第几步该看第几级"。
