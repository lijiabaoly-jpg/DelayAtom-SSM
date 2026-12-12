"""
时延图消息传递（手稿第 2.2–2.3 节，式 (3)、(5)、(6)，以及式 (7) 中的 C_uv 聚合）。

每条有向边 e = (u, v) 有：
  ρ_e ∈ R^M   混合 logits，α_e = softmax(ρ_e)，h_e(τ) = Σ_m α_{e,m} φ_m(τ)        式 (3)
  g_e ∈ R     标量增益（源训练初值为 1）                                          式 (6)
  c_e ∈ R^d   对角耦合 C_uv = diag(c_uv)                                          式 (7)

第 k 步（k ≥ 1）的消息与聚合：
  m^{(k)}_{u→v,r} = g_uv Σ_{τ=0}^{L−1} h_uv(τ) z^{(k−1)}_{u,r−τ}                    式 (6)
  接收节点的输入 = Σ_{u:(u,v)∈E} C_uv m^{(k)}_{u→v,r}
核与增益在 K 步之间共享，所以每条有向边恰好有一个核和一个增益。窗口第一分钟之前的状态为零。

本模块提供两种等价实现：
  频域（默认，model.py 中使用）：mixing_matrix_f() 给出 G[v, s, :, f] = g_e c_e H_e(f)，
      消息求和变为每个频率上的一次矩阵乘法；
  时域参照（messages_reference()）：逐条边做直接因果卷积，与式 (6) 逐项对应，用于核对。
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DelayMessagePassing(nn.Module):

    def __init__(self, edge_index: torch.Tensor, n_nodes: int, M: int, d: int,
                 rho_init_std: float = 0.0, coupling_init_scale: float = 0.3):
        super().__init__()
        edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        if edge_index.ndim != 2 or edge_index.shape[1] != 2:
            raise ValueError("edge_index must have shape (n_edges, 2)")
        self.n_edges = edge_index.shape[0]
        self.n_nodes = n_nodes
        self.M = M
        self.d = d
        self.register_buffer("src", edge_index[:, 0].clone(), persistent=False)
        self.register_buffer("dst", edge_index[:, 1].clone(), persistent=False)

        # 式 (3) 的混合 logits ρ_e：初值为 0，每个核从三个原子的等权混合开始（第 3.1(7) 节）；
        # 各边之间的对称性由耦合 c 的随机初值打破。没有消息能到达煤气节点的边（e16→）梯度为零，
        # 熵正则在均匀点也是驻点，所以它保持 α = 1/M（第 3.4.2 节）。rho_init_std > 0 时改为随机初值。
        init = torch.randn(self.n_edges, M) * rho_init_std if rho_init_std > 0 else torch.zeros(self.n_edges, M)
        self.rho = nn.Parameter(init)
        # 式 (6) 的边增益 g_e：源训练初值为 1（第 2.5 节、第 3.1(7) 节）
        self.gain = nn.Parameter(torch.ones(self.n_edges))
        # 式 (7) 的对角耦合 c_uv：按接收节点入度缩放，使初始状态量级稳定（实现选择，手稿未规定）
        in_degree = torch.bincount(edge_index[:, 1], minlength=n_nodes).clamp(min=1).float()
        scale = coupling_init_scale / torch.sqrt(in_degree[edge_index[:, 1]])
        self.c = nn.Parameter(torch.randn(self.n_edges, d) * scale.unsqueeze(-1))

    # ------------------------------------------------------------------ 核
    def alpha(self) -> torch.Tensor:
        """α_e = softmax(ρ_e)，形状 (E, M)。"""
        return torch.softmax(self.rho, dim=-1)

    def kernels(self, atoms: torch.Tensor) -> torch.Tensor:
        """式 (3)：h_e = Σ_m α_{e,m} φ_m，形状 (E, L)，每行和为 1。"""
        return self.alpha() @ atoms

    def entropy_penalty(self) -> torch.Tensor:
        """式 (5) 中不含 λ_sp 的部分：−Σ_e Σ_m α_{e,m} ln α_{e,m}。"""
        log_alpha = torch.log_softmax(self.rho, dim=-1)
        return -(log_alpha.exp() * log_alpha).sum()

    def coupling(self, delta_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """有效耦合 c_uv（LoRA-edge / LoRA-all 时加上低秩更新 ΔC）。"""
        return self.c if delta_c is None else self.c + delta_c

    # ------------------------------------------------------------------ 频域实现
    def mixing_matrix_f(self, atoms: torch.Tensor, n_fft: int,
                        delta_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """返回 G，形状 (N, N, d, F)，G[v, s, :, f] = g_e c_e H_e(f)，e = (s, v)。

        对源状态的频谱 Z_f[b, s, :, f] 做 Σ_s G[v, s] Z_f[s]，即得接收节点 v 的消息和（式 (6)–(7)）。
        """
        h = self.kernels(atoms)                                    # (E, L)
        h_f = torch.fft.rfft(h, n=n_fft)                           # (E, F)
        coef = self.gain.unsqueeze(-1) * self.coupling(delta_c)    # (E, d)
        vals = h_f.unsqueeze(1) * coef.unsqueeze(-1).to(h_f.dtype)  # (E, d, F)
        N = self.n_nodes
        G = torch.zeros(N * N, self.d, h_f.shape[-1], dtype=h_f.dtype, device=h_f.device)
        G = G.index_add(0, self.dst * N + self.src, vals)
        return G.view(N, N, self.d, h_f.shape[-1])

    # ------------------------------------------------------------------ 时域参照实现
    def messages_reference(self, z_prev: torch.Tensor, atoms: torch.Tensor,
                           delta_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """逐条边直接因果卷积（式 (6)），再按 C_uv 求和到接收节点。

        z_prev: (B, N, T, d) 第 k−1 步状态（已乘 (IA)³ 缩放，如启用）
        返回:   (B, N, T, d) 每个节点在第 k 步收到的输入 Σ_u C_uv m_{u→v}
        """
        B, N, T, d = z_prev.shape
        h = self.kernels(atoms)                       # (E, L)
        L = h.shape[-1]
        coef = self.coupling(delta_c)                 # (E, d)
        out = torch.zeros_like(z_prev)
        for e in range(self.n_edges):
            s, v = int(self.src[e]), int(self.dst[e])
            sig = z_prev[:, s].permute(0, 2, 1).reshape(B * d, 1, T)       # (B·d, 1, T)
            sig = F.pad(sig, (L - 1, 0))                                   # 窗口前状态为零
            w = h[e].flip(0).view(1, 1, L)
            conv = F.conv1d(sig, w).view(B, d, T).permute(0, 2, 1)         # Σ_τ h(τ) z_{r−τ}
            msg = self.gain[e] * conv                                      # 式 (6)
            out[:, v] = out[:, v] + msg * coef[e]                          # C_uv m
        return out

    def extra_repr(self) -> str:
        return f"n_edges={self.n_edges}, n_nodes={self.n_nodes}, M={self.M}, d={self.d}"


def next_pow2(n: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(n, 1)))))
