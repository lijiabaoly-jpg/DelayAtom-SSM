"""Diagonal state-space recurrence for each node and propagation step (Eq. 7).

For a zero initial state, z[r] = A z[r-1] + s[r] is equivalent to causal
convolution of the drive s with the sequence of powers of A. Each diagonal
entry of A is a sigmoid of a learned parameter."""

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
        # Initialize transition coefficients uniformly in (lo, hi).
        abar0 = torch.empty(n_nodes, d).uniform_(lo, hi)
        self.a = nn.Parameter(torch.log(abar0) - torch.log1p(-abar0))
        # Each row stores the projection of one observed scalar.
        self.B = nn.Parameter(torch.randn(n_observed, d) / math.sqrt(d))

    def abar(self) -> torch.Tensor:
        """Return the diagonal transition coefficients of shape (n_nodes, d)."""
        return torch.sigmoid(self.a)

    def input_projection(self, delta_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the input projections with an optional LoRA update."""
        return self.B if delta_b is None else self.B + delta_b

    # Frequency-domain implementation
    def transition_kernel_f(self, T: int, n_fft: int) -> torch.Tensor:
        """Transform the first T powers of each transition coefficient to the frequency domain."""
        n = torch.arange(T, device=self.a.device, dtype=self.a.dtype)
        log_abar = torch.nn.functional.logsigmoid(self.a)             # Stable log of the transition coefficients
        kern = torch.exp(log_abar.unsqueeze(-1) * n)                   # (N, d, T)
        return torch.fft.rfft(kern, n=n_fft)

    def drive_f(self, x_f: torch.Tensor, delta_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Project observed input spectra and append zero drives for latent nodes.

        The result has shape (batch, nodes, channels, frequencies).
        """
        Bmat = self.input_projection(delta_b).to(x_f.dtype)           # (n_obs, d)
        obs = x_f.unsqueeze(2) * Bmat.unsqueeze(0).unsqueeze(-1)      # (Bsz, n_obs, d, F)
        pad = torch.zeros(x_f.shape[0], self.n_nodes - self.n_observed, self.d, x_f.shape[-1],
                          dtype=x_f.dtype, device=x_f.device)
        return torch.cat([obs, pad], dim=1)

    # Time-domain reference
    def drive_reference(self, x: torch.Tensor, delta_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Project observed inputs to (batch, nodes, time, channels) with zero latent drives."""
        Bmat = self.input_projection(delta_b)                          # (n_obs, d)
        obs = x.permute(0, 2, 1).unsqueeze(-1) * Bmat.unsqueeze(0).unsqueeze(2)
        pad = torch.zeros(x.shape[0], self.n_nodes - self.n_observed, x.shape[1], self.d,
                          dtype=x.dtype, device=x.device)
        return torch.cat([obs, pad], dim=1)

    def recur_reference(self, s: torch.Tensor) -> torch.Tensor:
        """Scan the time axis from a zero initial state, preserving the input shape."""
        abar = self.abar().unsqueeze(0)                                # (1, N, d)
        state = torch.zeros_like(s[:, :, 0])
        out = []
        for r in range(s.shape[2]):
            state = abar * state + s[:, :, r]
            out.append(state)
        return torch.stack(out, dim=2)

    def extra_repr(self) -> str:
        return f"n_nodes={self.n_nodes}, n_observed={self.n_observed}, d={self.d}"
