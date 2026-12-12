"""
对角线性状态空间骨干（手稿第 2.4 节，式 (7)）。

  z^{(k)}_{v,r} = A_v z^{(k)}_{v,r−1} + δ_v B_v x̃_{v,r} + Σ_{u:(u,v)∈E} C_uv m^{(k)}_{u→v,r},   k = 0, 1, …, K

  A_v = diag(sigmoid(a_v))，a_v ∈ R^d        （14 × d 个参数，保证每个模态稳定）
  B_v ∈ R^{d×1}，只对观测节点存在（δ_v = 1） （11 × d 个参数）
  潜在煤气节点 δ_v = 0；k = 0 时消息和为空；窗口第一分钟之前的状态为零。

递推 z_r = A z_{r−1} + s_r（z_{−1} = 0）等价于与核 A^n（n = 0..T−1）的因果卷积，
频域实现用这一点一次算完整个窗口；recur_reference() 是逐分钟递推的参照实现。
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class DiagonalSSM(nn.Module):

    def __init__(self, n_nodes: int, n_observed: int, d: int,
                 a_init_range: Tuple[float, float] = (0.5, 0.9)):
        super().__init__()
        self.n_nodes = n_nodes
        self.n_observed = n_observed
        self.d = d
        lo, hi = a_init_range
        if not (0.0 < lo < hi < 1.0):
            raise ValueError("a_init_range must satisfy 0 < lo < hi < 1")
        # 初值：sigmoid(a) 在 (lo, hi) 内均匀分布（实现选择，手稿未规定）
        abar0 = torch.empty(n_nodes, d).uniform_(lo, hi)
        self.a = nn.Parameter(torch.log(abar0) - torch.log1p(-abar0))
        # B_v 的堆叠，形状 (n_observed, d)；第 v 行即 B_v ∈ R^{d×1}
        self.B = nn.Parameter(torch.randn(n_observed, d) / math.sqrt(d))

    def abar(self) -> torch.Tensor:
        """A_v 的对角元 sigmoid(a_v)，形状 (N, d)。"""
        return torch.sigmoid(self.a)

    def input_projection(self, delta_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """有效输入投影 (n_observed, d)（LoRA-all 时加上 ΔB）。"""
        return self.B if delta_b is None else self.B + delta_b

    # ------------------------------------------------------------------ 频域实现
    def transition_kernel_f(self, T: int, n_fft: int) -> torch.Tensor:
        """核 A^n（n = 0..T−1）的频谱，形状 (N, d, F)。"""
        n = torch.arange(T, device=self.a.device, dtype=self.a.dtype)
        log_abar = torch.nn.functional.logsigmoid(self.a)             # ln sigmoid(a)，数值稳定
        kern = torch.exp(log_abar.unsqueeze(-1) * n)                   # (N, d, T)
        return torch.fft.rfft(kern, n=n_fft)

    def drive_f(self, x_f: torch.Tensor, delta_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """观测驱动 δ_v B_v x̃_v 的频谱，形状 (Bsz, N, d, F)；煤气节点为零。

        x_f: (Bsz, n_observed, F)，即 x̃ 各观测通道的频谱。
        """
        Bmat = self.input_projection(delta_b).to(x_f.dtype)           # (n_obs, d)
        obs = x_f.unsqueeze(2) * Bmat.unsqueeze(0).unsqueeze(-1)      # (Bsz, n_obs, d, F)
        pad = torch.zeros(x_f.shape[0], self.n_nodes - self.n_observed, self.d, x_f.shape[-1],
                          dtype=x_f.dtype, device=x_f.device)
        return torch.cat([obs, pad], dim=1)

    # ------------------------------------------------------------------ 时域参照实现
    def drive_reference(self, x: torch.Tensor, delta_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (Bsz, T, n_observed) → (Bsz, N, T, d)，煤气节点为零。"""
        Bmat = self.input_projection(delta_b)                          # (n_obs, d)
        obs = x.permute(0, 2, 1).unsqueeze(-1) * Bmat.unsqueeze(0).unsqueeze(2)
        pad = torch.zeros(x.shape[0], self.n_nodes - self.n_observed, x.shape[1], self.d,
                          dtype=x.dtype, device=x.device)
        return torch.cat([obs, pad], dim=1)

    def recur_reference(self, s: torch.Tensor) -> torch.Tensor:
        """逐分钟递推 z_r = A z_{r−1} + s_r，z_{−1} = 0。s: (Bsz, N, T, d)。"""
        abar = self.abar().unsqueeze(0)                                # (1, N, d)
        state = torch.zeros_like(s[:, :, 0])
        out = []
        for r in range(s.shape[2]):
            state = abar * state + s[:, :, r]
            out.append(state)
        return torch.stack(out, dim=2)

    def extra_repr(self) -> str:
        return f"n_nodes={self.n_nodes}, n_observed={self.n_observed}, d={self.d}"
