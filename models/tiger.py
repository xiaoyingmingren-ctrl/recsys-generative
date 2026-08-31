"""TIGER 生成式检索模型（Google 2022, Recommender Systems with Generative Retrieval）。

输入: 用户历史物品的语义 ID 序列（每物品 num_levels 个 token，展平）
输出: 自回归生成下一个物品的语义 ID（num_levels 步）+ EOS

词表设计:
    0=PAD, 1=BOS, 2=EOS, 语义 token = 3 + level * codebook_size + code
    不同级别的码不共享 token，模型可学到"第几步该看第几级"。
结构: nn.Transformer 编码器（历史）+ 解码器（因果 + 交叉注意力），T5 风格。
"""
import math

import torch
import torch.nn as nn

PAD, BOS, EOS = 0, 1, 2


def vocab_size(num_levels: int, codebook_size: int) -> int:
    return 3 + num_levels * codebook_size


def sem_to_tokens(sem_ids, num_levels: int, codebook_size: int) -> torch.Tensor:
    """(B, num_levels) 或 (num_levels,) 的码 -> 加偏移后的 token。"""
    offset = 3 + torch.arange(num_levels, device=sem_ids.device) * codebook_size
    return sem_ids + offset


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TIGER(nn.Module):
    def __init__(self, vocab: int, d_model: int = 128, n_enc: int = 2, n_dec: int = 2,
                 n_heads: int = 4, ff_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.pos_enc = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_enc)
        dec_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, n_dec)
        self.out = nn.Linear(d_model, vocab)
        self.d_model = d_model

    def encode(self, src: torch.Tensor, src_pad_mask: torch.Tensor) -> torch.Tensor:
        """src (B, L) 历史 token；pad mask True=填充位。返回 memory (B, L, d)。"""
        x = self.pos_enc(self.tok_emb(src) * math.sqrt(self.d_model))
        return self.encoder(x, src_key_padding_mask=src_pad_mask)

    def forward(self, src, src_pad_mask, tgt_in):
        """tgt_in (B, T) 从 BOS 起；返回 (B, T, vocab) logits。"""
        memory = self.encode(src, src_pad_mask)
        x = self.pos_enc(self.tok_emb(tgt_in) * math.sqrt(self.d_model))
        causal = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1), device=tgt_in.device)
        h = self.decoder(x, memory, tgt_mask=causal, memory_key_padding_mask=src_pad_mask)
        return self.out(h)

    def decode_step(self, tgt_in, memory, src_pad_mask):
        """beam search 用：对 (B, T) 已生成前缀返回最后一步 logits (B, vocab)。

        memory 是单用户编码结果，通过 expand 复制到 batch 维。
        """
        bsz = tgt_in.size(0)
        x = self.pos_enc(self.tok_emb(tgt_in) * math.sqrt(self.d_model))
        causal = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1), device=tgt_in.device)
        mem = memory.expand(bsz, -1, -1)
        mem_pad = src_pad_mask.expand(bsz, -1)
        h = self.decoder(x, mem, tgt_mask=causal, memory_key_padding_mask=mem_pad)
        return self.out(h[:, -1])
