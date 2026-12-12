"""
共享对数正态时延原子（手稿第 2.2 节，式 (2) 与式 (4)）。

  φ_m(τ) = (1 / Z_m) · 1/(τ + 1) · exp( −(ln(τ + 1) − μ_m)² / (2 σ_m²) ),   τ = 0, 1, …, L − 1
  Z_m = Σ_τ φ_m(τ)（归一化为单位和）

可学习参数为 μ_m 与 log σ_m（σ_m = exp(log σ_m) > 0），共 2M 个（M = 3 时为 6 个）。
原子定义在非负滞后上（含 τ = 0），因为模型输入只有过程变量，这一因果结构不会让任何煤气测量进入模型。
峰值位置 e^(μ_m − σ_m²) − 1 分钟。
"""
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

# 第 3.1(7) 节：初值 (μ1, μ2, μ3) = (1.5, 3.0, 4.0)，σ_m = 0.5，初始峰值约 2.5、15、42 min
DEFAULT_INIT_MU = (1.5, 3.0, 4.0)
DEFAULT_INIT_SIGMA = 0.5


def default_init_mu(M: int) -> Sequence[float]:
    """M = 3 时用手稿给出的初值；其他 M（选择 M 时用）在同一对数滞后范围内等距排布。"""
    if M == len(DEFAULT_INIT_MU):
        return DEFAULT_INIT_MU
    if M == 1:
        return (DEFAULT_INIT_MU[1],)
    lo, hi = DEFAULT_INIT_MU[0], DEFAULT_INIT_MU[-1]
    return tuple(lo + (hi - lo) * i / (M - 1) for i in range(M))


class LognormalDelayAtoms(nn.Module):
    """M 个共享的对数正态时延原子，forward() 返回 (M, L) 的单位和非负核。"""

    def __init__(self, M: int = 3, L: int = 180,
                 init_mu: Optional[Sequence[float]] = None,
                 init_sigma: float = DEFAULT_INIT_SIGMA):
        super().__init__()
        if L < 2:
            raise ValueError("kernel length L must be at least 2")
        self.M = M
        self.L = L
        init_mu = default_init_mu(M) if init_mu is None else tuple(init_mu)
        if len(init_mu) != M:
            raise ValueError(f"init_mu has {len(init_mu)} values, expected M = {M}")
        self.mu = nn.Parameter(torch.tensor(init_mu, dtype=torch.float32))
        self.log_sigma = nn.Parameter(torch.full((M,), math.log(init_sigma), dtype=torch.float32))
        self.register_buffer("tau", torch.arange(L, dtype=torch.float32), persistent=False)

    @property
    def sigma(self) -> torch.Tensor:
        return torch.exp(self.log_sigma)

    def forward(self) -> torch.Tensor:
        """式 (2)：返回 φ，形状 (M, L)，每行和为 1。"""
        log_lag = torch.log1p(self.tau)                       # ln(τ + 1)
        mu = self.mu.unsqueeze(-1)
        sigma = self.sigma.unsqueeze(-1)
        unnorm = torch.exp(-((log_lag - mu) ** 2) / (2.0 * sigma ** 2)) / (self.tau + 1.0)
        return unnorm / unnorm.sum(dim=-1, keepdim=True)

    def peaks(self) -> torch.Tensor:
        """各原子的峰值位置（分钟）：e^(μ − σ²) − 1。"""
        return torch.exp(self.mu - self.sigma ** 2) - 1.0

    def smoothness_penalty(self, atoms: Optional[torch.Tensor] = None) -> torch.Tensor:
        """式 (4) 中不含 λ_sm 的部分：Σ_m Σ_{τ=1}^{L−1} (φ_m(τ) − φ_m(τ − 1))²。"""
        atoms = self.forward() if atoms is None else atoms
        diff = atoms[:, 1:] - atoms[:, :-1]
        return (diff ** 2).sum()
