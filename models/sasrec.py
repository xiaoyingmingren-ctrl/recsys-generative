"""SASRec 风格判别式序列基线（用于与 TIGER 生成式对比）。

结构: 可学习物品 embedding -> Transformer Encoder -> 最后位置隐状态
      -> 与全体物品 embedding 做内积 -> 全 softmax 交叉熵（next-item 多分类）
推理: 对全部物品打分排序，取 Top-K（判别式不需要约束解码）。
"""
import torch
import torch.nn as nn

from models.tiger import PositionalEncoding


class SASRec(nn.Module):
    def __init__(self, n_items: int, d_model: int = 128, n_layers: int = 2,
                 n_heads: int = 4, ff_dim: int = 256, dropout: float = 0.1, max_len: int = 20):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, d_model, padding_idx=0)  # 0=PAD，物品从 1 起
        self.pos_enc = PositionalEncoding(d_model, max_len + 8)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.dropout = nn.Dropout(dropout)
        self.n_items = n_items

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq (B, L) 物品 ID（右补 0）；返回 (B, n_items) 最后有效位置的打分。

        右补 0 时最后有效位置各不相同，用"位置向后传播"技巧：把 PAD 位置
        替换为前一个位置的隐状态（layer norm 后近似），最后取序列末位。
        """
        pad_mask = seq.eq(0)
        x = self.pos_enc(self.item_emb(seq))
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        # 每行最后一个非 PAD 位置的索引
        lengths = (~pad_mask).long().sum(dim=1).clamp(min=1)
        last_h = x[torch.arange(x.size(0)), lengths - 1]
        return last_h @ self.item_emb.weight[1:].T  # (B, n_items)

    @torch.no_grad()
    def topk(self, seq: torch.Tensor, k: int) -> torch.Tensor:
        """返回 (B, k) 物品索引（0 起，与 item_idx 一致）。"""
        return self(seq).topk(k, dim=-1).indices
