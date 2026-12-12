"""Shared lognormal delay atoms on discrete lags from zero to L - 1.

Each atom has a learnable location and log width. Evaluating the lognormal
shape at lag + 1 includes the current minute. Normalizing over the finite
support gives each atom unit mass."""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

# Initial continuous peaks are approximately 2.5, 15, and 42 minutes.
DEFAULT_INIT_MU = (1.5, 3.0, 4.0)
DEFAULT_INIT_SIGMA = 0.5


def default_init_mu(M: int) -> Sequence[float]:
    """Use the reference locations for three atoms and interpolate for other counts."""
    if M == len(DEFAULT_INIT_MU):
        return DEFAULT_INIT_MU
    if M == 1:
        return (DEFAULT_INIT_MU[1],)
    lo, hi = DEFAULT_INIT_MU[0], DEFAULT_INIT_MU[-1]
    return tuple(lo + (hi - lo) * i / (M - 1) for i in range(M))


class LognormalDelayAtoms(nn.Module):
    """Parameterize M shared delay distributions with positive widths."""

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
        """Return the unit-sum atoms as an (M, L) tensor (Eq. 2)."""
        log_lag = torch.log1p(self.tau)                       # ln(τ + 1)
        mu = self.mu.unsqueeze(-1)
        sigma = self.sigma.unsqueeze(-1)
        unnorm = torch.exp(-((log_lag - mu) ** 2) / (2.0 * sigma ** 2)) / (self.tau + 1.0)
        return unnorm / unnorm.sum(dim=-1, keepdim=True)

    def peaks(self) -> torch.Tensor:
        """Return continuous peak locations exp(mu - sigma²) - 1 in minutes."""
        return torch.exp(self.mu - self.sigma ** 2) - 1.0

    def smoothness_penalty(self, atoms: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Sum squared first differences across all atoms before weighting (Eq. 4)."""
        atoms = self.forward() if atoms is None else atoms
        diff = atoms[:, 1:] - atoms[:, :-1]
        return (diff ** 2).sum()
