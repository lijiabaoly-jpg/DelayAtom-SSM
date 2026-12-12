"""Delayed message passing on a directed process graph (Eqs. 3, 5–7).

Each edge mixes the shared atoms into a unit-sum kernel. A scalar gain
scales its delayed message, and a diagonal coupling maps the message to
the receiving state. All propagation steps reuse these edge parameters."""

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

        # Zero logits give each atom equal initial weight.
        # Random couplings break symmetry across edges.
        # The entropy gradient vanishes at the uniform mixture.
        init = torch.randn(self.n_edges, M) * rho_init_std if rho_init_std > 0 else torch.zeros(self.n_edges, M)
        self.rho = nn.Parameter(init)
        # Source training starts with unit edge gains.
        self.gain = nn.Parameter(torch.ones(self.n_edges))
        # Scale initial couplings by the inverse square root of the receiving degree.
        in_degree = torch.bincount(edge_index[:, 1], minlength=n_nodes).clamp(min=1).float()
        scale = coupling_init_scale / torch.sqrt(in_degree[edge_index[:, 1]])
        self.c = nn.Parameter(torch.randn(self.n_edges, d) * scale.unsqueeze(-1))

    # Edge kernels
    def alpha(self) -> torch.Tensor:
        """Return softmax mixture weights of shape (E, M)."""
        return torch.softmax(self.rho, dim=-1)

    def kernels(self, atoms: torch.Tensor) -> torch.Tensor:
        """Mix the shared atoms into E normalized kernels of length L (Eq. 3)."""
        return self.alpha() @ atoms

    def entropy_penalty(self) -> torch.Tensor:
        """Sum the entropies of the edge mixtures before weighting (Eq. 5)."""
        log_alpha = torch.log_softmax(self.rho, dim=-1)
        return -(log_alpha.exp() * log_alpha).sum()

    def coupling(self, delta_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the stacked diagonal couplings with an optional LoRA update."""
        return self.c if delta_c is None else self.c + delta_c

    # Frequency-domain propagation
    def mixing_matrix_f(self, atoms: torch.Tensor, n_fft: int,
                        delta_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Build the frequency-domain operator of shape (N, N, d, F).

        Entry [v, u] combines the kernel spectrum, gain, and channel-wise
        coupling for messages from node u to node v.
        """
        h = self.kernels(atoms)                                    # (E, L)
        h_f = torch.fft.rfft(h, n=n_fft)                           # (E, F)
        coef = self.gain.unsqueeze(-1) * self.coupling(delta_c)    # (E, d)
        vals = h_f.unsqueeze(1) * coef.unsqueeze(-1).to(h_f.dtype)  # (E, d, F)
        N = self.n_nodes
        G = torch.zeros(N * N, self.d, h_f.shape[-1], dtype=h_f.dtype, device=h_f.device)
        G = G.index_add(0, self.dst * N + self.src, vals)
        return G.view(N, N, self.d, h_f.shape[-1])

    # Time-domain reference
    def messages_reference(self, z_prev: torch.Tensor, atoms: torch.Tensor,
                           delta_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Convolve each source history and accumulate messages at each receiver.

        Both the previous states and the aggregated messages have shape
        (batch, nodes, time, channels). Left padding enforces causality.
        """
        B, N, T, d = z_prev.shape
        h = self.kernels(atoms)                       # (E, L)
        L = h.shape[-1]
        coef = self.coupling(delta_c)                 # (E, d)
        out = torch.zeros_like(z_prev)
        for e in range(self.n_edges):
            s, v = int(self.src[e]), int(self.dst[e])
            sig = z_prev[:, s].permute(0, 2, 1).reshape(B * d, 1, T)       # (B·d, 1, T)
            sig = F.pad(sig, (L - 1, 0))                                   # Zero history before the window
            w = h[e].flip(0).view(1, 1, L)
            conv = F.conv1d(sig, w).view(B, d, T).permute(0, 2, 1)         # Σ_τ h(τ) z_{r−τ}
            msg = self.gain[e] * conv                                      # Eq. 6
            out[:, v] = out[:, v] + msg * coef[e]                          # C_uv m
        return out

    def extra_repr(self) -> str:
        return f"n_edges={self.n_edges}, n_nodes={self.n_nodes}, M={self.M}, d={self.d}"


def next_pow2(n: int) -> int:
    return 1 << max(0, int(math.ceil(math.log2(max(n, 1)))))
