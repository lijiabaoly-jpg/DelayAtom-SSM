"""DelayAtom-SSM for zero-horizon blast furnace soft sensing.

At step zero, only observed nodes receive a measurement. Each subsequent
step combines the same local input with delayed messages from the previous
step. A shared decoder reads the final gas-node states at the last minute.
All recurrences start from zero at the beginning of each window."""

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import graph as G
from .atoms import LognormalDelayAtoms
from .graph_conv import DelayMessagePassing, next_pow2
from .ssm_block import DiagonalSSM


class DelayAtomSSM(nn.Module):
    """Estimate CO, CO2, and gas utilization from process measurements.

    Args:
        d: Number of state channels per node.
        M: Number of shared lognormal delay atoms.
        L: Number of discrete lags, including lag zero.
        K: Number of message-passing steps after initialization.
        T0: Additional warm-up samples for the state recurrences.
        edge_index: Directed edges in (source, destination) order, shape (E, 2).
        n_nodes: Total number of observed and latent nodes.
        n_observed: Number of observed nodes, indexed from zero.
        gas_nodes: Latent node indices in decoder output order.
        init_mu: Initial log-lag locations for the atoms.
        init_sigma: Initial width shared by all atoms at initialization.
        impl: Use "fft" for frequency-domain propagation or "reference"
            for direct causal convolution and explicit time stepping.
    """

    def __init__(self, d: int = 32, M: int = 3, L: int = 180, K: int = 3, T0: int = 64,
                 edge_index: Optional[torch.Tensor] = None,
                 n_nodes: int = G.N_NODES, n_observed: int = G.N_OBSERVED,
                 gas_nodes: Sequence[int] = G.GAS_NODES,
                 init_mu: Optional[Sequence[float]] = None, init_sigma: float = 0.5,
                 impl: str = "fft"):
        super().__init__()
        if impl not in ("fft", "reference"):
            raise ValueError("impl must be 'fft' or 'reference'")
        if K < 1:
            raise ValueError("K must be at least 1")
        gas_nodes = tuple(int(v) for v in gas_nodes)
        if any(v < n_observed for v in gas_nodes):
            raise ValueError("gas nodes must not be observed nodes (indices >= n_observed)")
        self.d, self.M, self.L, self.K, self.T0 = d, M, L, K, T0
        self.n_nodes, self.n_observed = n_nodes, n_observed
        self.impl = impl
        if edge_index is None:
            edge_index = G.edge_index_tensor()
        edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        self._edges = [tuple(int(a) for a in row) for row in edge_index.tolist()]
        self._gas = gas_nodes
        self.register_buffer("gas_index", torch.tensor(gas_nodes, dtype=torch.long), persistent=False)

        self.atoms = LognormalDelayAtoms(M=M, L=L, init_mu=init_mu, init_sigma=init_sigma)
        self.mp = DelayMessagePassing(edge_index, n_nodes=n_nodes, M=M, d=d)
        self.ssm = DiagonalSSM(n_nodes=n_nodes, n_observed=n_observed, d=d)
        self.decoder_hidden = nn.Linear(d, d)   # W1, b1
        self.decoder_out = nn.Linear(d, 1)      # w2, b2

        # Optional adapters are disabled at initialization.
        self.register_parameter("ia3_scale", None)
        self.lora = nn.ParameterDict()
        self.lora_scope: Optional[str] = None

    # Model properties
    @property
    def T_in(self) -> int:
        """Return the input length K * (L - 1) + T0 in minutes (Eq. 9)."""
        return G.required_window(self.K, self.L, self.T0)

    @property
    def edges(self) -> List[tuple]:
        return list(self._edges)

    @property
    def gains(self) -> torch.Tensor:
        return self.mp.gain

    def atom_peaks(self) -> torch.Tensor:
        return self.atoms.peaks()

    def effective_gain_mask(self) -> torch.Tensor:
        """Identify gains that can influence an output within K steps."""
        mask = G.effective_edge_mask(self.K, self._edges,
                                     observed=range(self.n_observed), outputs=self._gas)
        return torch.tensor(mask, dtype=torch.bool)

    def gain_change(self, source_gains: torch.Tensor) -> torch.Tensor:
        """Return target gains minus the fitted source gains (Eq. 11)."""
        return self.mp.gain.detach() - source_gains.detach().to(self.mp.gain.device)

    # Forward propagation
    def forward(self, x: torch.Tensor, return_states: bool = False):
        """Estimate gas composition at the final minute of each window.

        Args:
            x: Normalized process measurements of shape (batch, time, n_observed).
            return_states: Include the states from steps 0 through K.

        Returns:
            Normalized estimates of shape (batch, number of gas nodes).
            With return_states=True, return (estimates, states), where each
            state tensor has shape (batch, n_nodes, time, d).
        """
        if x.ndim != 3 or x.shape[-1] != self.n_observed:
            raise ValueError(f"expected input of shape (batch, T, {self.n_observed}) "
                             f"with process variables only, got {tuple(x.shape)}")
        if x.shape[1] < self.L:
            raise ValueError(f"window of {x.shape[1]} min is shorter than the kernel length L = {self.L}")
        atoms = self.atoms()
        if self.impl == "fft":
            z_out, states = self._propagate_fft(x, atoms, return_states)
        else:
            z_out, states = self._propagate_reference(x, atoms, return_states)
        y = self._decode(z_out)
        return (y, states) if return_states else y

    def _scale_states(self, z: torch.Tensor, node_axis: int = 1, channel_axis: int = -1) -> torch.Tensor:
        """Apply node-specific IA3 scales before reading states for messages."""
        if self.ia3_scale is None:
            return z
        shape = [1] * z.ndim
        shape[node_axis] = self.n_nodes
        shape[channel_axis] = self.d
        return z * self.ia3_scale.view(*shape)

    def _propagate_fft(self, x, atoms, return_states):
        Bsz, T, _ = x.shape
        n_fft = next_pow2(2 * T + self.L - 2)   # Pad for both convolutions to prevent circular aliasing.
        x_f = torch.fft.rfft(x.transpose(1, 2), n=n_fft)                       # (B, 11, F)
        drive_f = self.ssm.drive_f(x_f, self._delta_b())                         # (B, N, d, F)
        a_f = self.ssm.transition_kernel_f(T, n_fft)                             # (N, d, F)
        g_f = self.mp.mixing_matrix_f(atoms, n_fft, self._delta_c())             # (N, N, d, F)

        z = torch.fft.irfft(a_f * drive_f, n=n_fft)[..., :T]                    # Step 0, (B, N, d, T)
        states = [z] if return_states else None
        for _ in range(self.K):
            z_f = torch.fft.rfft(self._scale_states(z, node_axis=1, channel_axis=2), n=n_fft)
            msg_f = torch.einsum("vsdf,bsdf->bvdf", g_f, z_f)                    # Σ_u C_uv m_{u→v}
            z = torch.fft.irfft(a_f * (drive_f + msg_f), n=n_fft)[..., :T]
            if return_states:
                states.append(z)
        z_out = z[:, self.gas_index, :, T - 1]                                   # (B, 3, d)
        if return_states:
            states = [s.permute(0, 1, 3, 2) for s in states]                     # → (B, N, T, d)
        return z_out, states

    def _propagate_reference(self, x, atoms, return_states):
        T = x.shape[1]
        drive = self.ssm.drive_reference(x, self._delta_b())                     # (B, N, T, d)
        z = self.ssm.recur_reference(drive)
        states = [z] if return_states else None
        for _ in range(self.K):
            u = self.mp.messages_reference(self._scale_states(z, node_axis=1, channel_axis=3),
                                           atoms, self._delta_c())
            z = self.ssm.recur_reference(drive + u)
            if return_states:
                states.append(z)
        return z[:, self.gas_index, T - 1, :], states

    def _decode(self, z_out: torch.Tensor) -> torch.Tensor:
        """Apply the same two-layer GELU decoder to each output node (Eq. 8)."""
        if self.ia3_scale is not None:
            z_out = z_out * self.ia3_scale[self.gas_index].unsqueeze(0)
        w1 = self.decoder_hidden.weight
        delta_w1 = self._delta_w1()
        if delta_w1 is not None:
            w1 = w1 + delta_w1
        hidden = F.gelu(F.linear(z_out, w1, self.decoder_hidden.bias))
        return self.decoder_out(hidden).squeeze(-1)

    # Regularization and loss
    def regularization(self, lam_sm: float = 0.01, lam_sp: float = 0.001) -> torch.Tensor:
        """Combine atom smoothness and mixture entropy penalties (Eqs. 4 and 5)."""
        return lam_sm * self.atoms.smoothness_penalty() + lam_sp * self.mp.entropy_penalty()

    def loss(self, y_hat: torch.Tensor, y: torch.Tensor,
             lam_sm: float = 0.01, lam_sp: float = 0.001) -> torch.Tensor:
        """Compute mean squared error over samples and targets plus regularization (Eq. 10)."""
        return F.mse_loss(y_hat, y) + self.regularization(lam_sm, lam_sp)

    # Parameter groups and counts
    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        return {
            "input_projection": [self.ssm.B],
            "transition": [self.ssm.a],
            "edge_coupling": [self.mp.c],
            "mixing_logits": [self.mp.rho],
            "atoms": [self.atoms.mu, self.atoms.log_sigma],
            "gains": [self.mp.gain],
            "decoder": [self.decoder_hidden.weight, self.decoder_hidden.bias,
                        self.decoder_out.weight, self.decoder_out.bias],
        }

    def base_parameters(self) -> List[nn.Parameter]:
        """Return the base model parameters, excluding optional adapters."""
        return [p for group in self.parameter_groups().values() for p in group]

    def backbone_parameters(self) -> List[nn.Parameter]:
        """Return all base parameters except the directed edge gains."""
        groups = self.parameter_groups()
        return [p for name, group in groups.items() if name != "gains" for p in group]

    def decoder_parameters(self) -> List[nn.Parameter]:
        return self.parameter_groups()["decoder"]

    def adapter_parameters(self) -> List[nn.Parameter]:
        params = list(self.lora.values())
        if self.ia3_scale is not None:
            params.insert(0, self.ia3_scale)
        return params

    def parameter_breakdown(self) -> Dict[str, int]:
        counts = {name: sum(p.numel() for p in group) for name, group in self.parameter_groups().items()}
        counts["total"] = sum(counts.values())
        return counts

    # Optional adapters
    def enable_ia3(self) -> nn.Parameter:
        """Initialize one IA3 scale per node and channel to unity."""
        self.ia3_scale = nn.Parameter(torch.ones(self.n_nodes, self.d, device=self.mp.c.device,
                                                 dtype=self.mp.c.dtype))
        return self.ia3_scale

    def enable_lora(self, rank: int, scope: str = "edge", generator: Optional[torch.Generator] = None):
        """Add rank-r updates to the frozen model when used for LoRA adaptation.

        The edge scope updates the stacked coupling matrix C (70r parameters
        by default). The all scope also updates B and W1 (177r in total).
        Zero-initialized left factors preserve the initial predictions.
        """
        if scope not in ("edge", "all"):
            raise ValueError("scope must be 'edge' or 'all'")
        if rank < 1:
            raise ValueError("rank must be at least 1")
        dev, dt = self.mp.c.device, self.mp.c.dtype

        def rand(*shape):
            return (torch.randn(*shape, generator=generator) / math.sqrt(rank)).to(device=dev, dtype=dt)

        E, d, n_obs = self.mp.n_edges, self.d, self.n_observed
        self.lora = nn.ParameterDict({
            "C_U": nn.Parameter(torch.zeros(E, rank, device=dev, dtype=dt)),
            "C_V": nn.Parameter(rand(d, rank)),
        })
        if scope == "all":
            self.lora["B_U"] = nn.Parameter(torch.zeros(d, rank, device=dev, dtype=dt))
            self.lora["B_V"] = nn.Parameter(rand(n_obs, rank))
            self.lora["W_U"] = nn.Parameter(torch.zeros(d, rank, device=dev, dtype=dt))
            self.lora["W_V"] = nn.Parameter(rand(d, rank))
        self.lora_scope = scope
        return list(self.lora.values())

    def disable_adapters(self) -> None:
        self.ia3_scale = None
        self.lora = nn.ParameterDict()
        self.lora_scope = None

    def _delta_c(self) -> Optional[torch.Tensor]:
        if "C_U" not in self.lora:
            return None
        return self.lora["C_U"] @ self.lora["C_V"].T                    # (38, 32)

    def _delta_b(self) -> Optional[torch.Tensor]:
        if "B_U" not in self.lora:
            return None
        return (self.lora["B_U"] @ self.lora["B_V"].T).T                # Store the transpose of the (d, n_observed) update.

    def _delta_w1(self) -> Optional[torch.Tensor]:
        if "W_U" not in self.lora:
            return None
        return self.lora["W_U"] @ self.lora["W_V"].T                    # (32, 32)

    def extra_repr(self) -> str:
        return (f"d={self.d}, M={self.M}, L={self.L}, K={self.K}, T_in={self.T_in}, "
                f"n_edges={self.mp.n_edges}, impl='{self.impl}'")
