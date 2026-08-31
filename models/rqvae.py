"""残差量化 VAE（RQ-VAE）：把物品语义向量量化为 L 级离散语义 ID。

TIGER 的第一步：item 文本向量 x (384d)
    -> encoder -> z (64d)
    -> 第 i 级从码本 codebook_i 里找最近码 c_i，残差 r_i = r_{i-1} - codebook_i[c_i]
    -> 语义 ID = (c_1, c_2, c_3)，加和量化向量 -> decoder 重构 x

实现要点:
- 直通估计（straight-through）：量化梯度直通，codebook 不走反向传播
- 码本 EMA 更新 + 死码重启（低使用率码位重置为随机样本），防码本坍塌
- 码本初始用 KMeans（比随机初始化稳定得多）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualQuantizer(nn.Module):
    """单级残差量化器：EMA 码本 + 死码重启。"""

    def __init__(self, dim: int, codebook_size: int = 256, decay: float = 0.99,
                 eps: float = 1e-5, restart_interval: int = 100, min_usage: float = 1.0):
        super().__init__()
        self.dim, self.codebook_size = dim, codebook_size
        self.decay, self.eps = decay, eps
        self.restart_interval, self.min_usage = restart_interval, min_usage
        self.register_buffer("codebook", torch.randn(codebook_size, dim))
        self.register_buffer("ema_size", torch.zeros(codebook_size))
        self.register_buffer("ema_sum", torch.randn(codebook_size, dim))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def init_from_data(self, data: torch.Tensor):
        """用数据样本随机初始化码本（KMeans 由外部完成更稳，这里兜底）。"""
        idx = torch.randint(0, data.size(0), (self.codebook_size,), device=data.device)
        self.codebook.copy_(data[idx])
        self.ema_sum.copy_(self.codebook)
        self.ema_size.fill_(1.0)

    def forward(self, residual: torch.Tensor):
        """返回 (量化结果[直通梯度], codes, commit_loss)。"""
        # 最近邻码：||r - c||^2 = ||r||^2 - 2 r.c + ||c||^2
        dist = (residual.pow(2).sum(-1, keepdim=True)
                - 2 * residual @ self.codebook.T
                + self.codebook.pow(2).sum(-1))
        codes = dist.argmin(dim=-1)
        quantized = F.embedding(codes, self.codebook)

        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(codes, self.codebook_size).float()
                new_size = onehot.sum(dim=0)
                new_sum = onehot.T @ residual
                self.ema_size.mul_(self.decay).add_(new_size, alpha=1 - self.decay)
                self.ema_sum.mul_(self.decay).add_(new_sum, alpha=1 - self.decay)
                self.steps += 1
                if self.steps % self.restart_interval == 0:
                    dead = self.ema_size < self.min_usage
                    n_dead = int(dead.sum())
                    if n_dead > 0:
                        replace = residual[torch.randint(0, residual.size(0), (n_dead,),
                                                        device=residual.device)]
                        self.codebook[dead] = replace
                        self.ema_sum[dead] = replace
                        self.ema_size[dead] = 1.0
                        print(f"[rq] 死码重启: {n_dead} 个码位")
                # EMA 码本更新（Laplace 平滑）
                n = self.ema_size.unsqueeze(1)
                self.codebook.copy_(self.ema_sum / (n + self.eps))

        commit_loss = F.mse_loss(residual, quantized.detach())
        quantized_st = residual + (quantized - residual).detach()
        return quantized_st, codes, commit_loss


class RQVAE(nn.Module):
    """多级残差量化 VAE。"""

    def __init__(self, input_dim: int = 384, latent_dim: int = 64, num_levels: int = 3,
                 codebook_size: int = 256, hidden_dim: int = 256, beta: float = 0.25):
        super().__init__()
        self.num_levels = num_levels
        self.beta = beta
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))
        self.quantizers = nn.ModuleList([
            ResidualQuantizer(latent_dim, codebook_size) for _ in range(num_levels)])

    @torch.no_grad()
    def init_codebooks(self, x: torch.Tensor):
        """KMeans 初始化第一级（作用于 z），其余级先用同分布兜底，训练中自适应。"""
        from sklearn.cluster import KMeans
        z = self.encoder(x).detach()
        km = KMeans(n_clusters=self.quantizers[0].codebook_size, n_init=3, random_state=42)
        km.fit(z.numpy())
        centers = torch.from_numpy(km.cluster_centers_).float()
        for q in self.quantizers:
            q.init_from_data(centers)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        residual, quantized_sum, codes, commit = z, 0.0, [], 0.0
        for q in self.quantizers:
            quantized_st, code, loss = q(residual)
            quantized_sum = quantized_sum + quantized_st
            codes.append(code)
            commit = commit + loss
            residual = residual - quantized_st.detach()  # 下一级量化残差
        recon = self.decoder(quantized_sum)
        recon_loss = F.mse_loss(recon, x)
        loss = recon_loss + self.beta * commit
        return loss, {"recon": recon_loss.item(), "commit": commit.item()}, torch.stack(codes, dim=1)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x (N, input_dim) -> 语义 ID (N, num_levels)。"""
        z = self.encoder(x)
        codes, residual = [], z
        for q in self.quantizers:
            _, code, _ = q(residual)
            codes.append(code)
            residual = residual - F.embedding(code, q.codebook)
        return torch.stack(codes, dim=1)
