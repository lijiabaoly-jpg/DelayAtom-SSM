"""
DelayAtom-SSM：严格软测量版本（手稿第 2 节，式 (1)–(11)）。

输入只有 11 个归一化过程变量的窗口 x̃_{t−T_in+1..t}（式 (1)），输出窗口最后一分钟 t 的
CO、CO2、GUR 估计值，预测时域为 0。任何时刻的煤气测量都不进入模型；三个煤气节点是潜在输出节点。

前向计算（每个样本独立，窗口第一分钟之前的状态为零）：
  k = 0：      z^{(0)}_v = 递推[ δ_v B_v x̃_v ]                                式 (7)，消息和为空
  k = 1..K：   m^{(k)}_{u→v} = g_uv · (h_uv ∗ z^{(k−1)}_u)                     式 (6)
              z^{(k)}_v = 递推[ δ_v B_v x̃_v + Σ_u C_uv m^{(k)}_{u→v} ]        式 (7)
  输出：       ŷ_{j,t} = w2ᵀ GELU(W1 z^{(K)}_{o_j,t} + b1) + b2                 式 (8)
其中“递推”指 z_r = A_v z_{r−1} + s_r。

参数（d = 32、M = 3、38 条有向边时共 3,263 个，第 2.4 节）：
  输入投影 B_v 352（11 × 32）、转移 a_v 448（14 × 32）、边耦合 c_uv 1,216（38 × 32）、
  混合 logits ρ_e 114（38 × 3）、原子 (μ_m, log σ_m) 6、边增益 g_e 38、解码器 1,089。

适配器（表 2）：(IA)³ 的 ℓ_v 与 LoRA 的低秩因子只在 enable_ia3() / enable_lora() 后存在，
不计入上面的 3,263 个参数。
"""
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
    """
    Parameters
    ----------
    d : 状态维度（默认 32）
    M : 共享时延原子个数（默认 3）
    L : 时延核长度，分钟（默认 180）
    K : 传播步数（默认 3）
    T0 : 递推预热段长度，分钟（默认 64）；T_in = K(L − 1) + T0（式 (9)）
    edge_index : (E, 2) 有向边；默认用表 1 的 38 条
    n_nodes, n_observed, gas_nodes : 图规模；观测节点必须是编号 0..n_observed−1
    init_mu, init_sigma : 原子初值（默认 (1.5, 3.0, 4.0) 与 0.5）
    impl : 'fft'（默认，频域实现，结果与 'reference' 一致）或 'reference'（逐边直接卷积 + 逐分钟递推）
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

        # 适配器（表 2），默认关闭
        self.register_parameter("ia3_scale", None)
        self.lora = nn.ParameterDict()
        self.lora_scope: Optional[str] = None

    # ================================================================== 基本属性
    @property
    def T_in(self) -> int:
        """式 (9)：每个样本需要的过程数据长度（分钟）。"""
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
        """能影响估计值的增益（K = 3 时 37/38，第 2.4 节）。"""
        mask = G.effective_edge_mask(self.K, self._edges,
                                     observed=range(self.n_observed), outputs=self._gas)
        return torch.tensor(mask, dtype=torch.bool)

    def gain_change(self, source_gains: torch.Tensor) -> torch.Tensor:
        """式 (11)：Δg_e = g_e^(tgt) − g_e^(src)。"""
        return self.mp.gain.detach() - source_gains.detach().to(self.mp.gain.device)

    # ================================================================== 前向
    def forward(self, x: torch.Tensor, return_states: bool = False):
        """
        x : (B, T, 11) 归一化过程变量窗口，最后一行是估计时刻 t；只接受观测节点，不接受煤气测量。
        返回 ŷ : (B, 3)，依次为 CO、CO2、GUR（以训练所用高炉的统计量归一化）。
        return_states=True 时另返回各步状态列表，每个形状 (B, N, T, d)。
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
        """(IA)³：凡被消息读取的状态都逐元素乘 ℓ_v（第 2.5(3) 节）。"""
        if self.ia3_scale is None:
            return z
        shape = [1] * z.ndim
        shape[node_axis] = self.n_nodes
        shape[channel_axis] = self.d
        return z * self.ia3_scale.view(*shape)

    def _propagate_fft(self, x, atoms, return_states):
        Bsz, T, _ = x.shape
        n_fft = next_pow2(2 * T + self.L - 2)   # 消息卷积 + 状态递推都不产生循环卷积混叠
        x_f = torch.fft.rfft(x.transpose(1, 2), n=n_fft)                       # (B, 11, F)
        drive_f = self.ssm.drive_f(x_f, self._delta_b())                         # (B, N, d, F)
        a_f = self.ssm.transition_kernel_f(T, n_fft)                             # (N, d, F)
        g_f = self.mp.mixing_matrix_f(atoms, n_fft, self._delta_c())             # (N, N, d, F)

        z = torch.fft.irfft(a_f * drive_f, n=n_fft)[..., :T]                    # 第 0 步，(B, N, d, T)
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
        """式 (8)：三个目标共用一个两层 MLP 解码器。z_out: (B, 3, d) → (B, 3)。"""
        if self.ia3_scale is not None:
            z_out = z_out * self.ia3_scale[self.gas_index].unsqueeze(0)
        w1 = self.decoder_hidden.weight
        delta_w1 = self._delta_w1()
        if delta_w1 is not None:
            w1 = w1 + delta_w1
        hidden = F.gelu(F.linear(z_out, w1, self.decoder_hidden.bias))
        return self.decoder_out(hidden).squeeze(-1)

    # ================================================================== 正则与损失
    def regularization(self, lam_sm: float = 0.01, lam_sp: float = 0.001) -> torch.Tensor:
        """Ω_φ + Ω_α（式 (4)–(5)）。λ_sm、λ_sp 应在源验证集上选择（第 2.5 节）。"""
        return lam_sm * self.atoms.smoothness_penalty() + lam_sp * self.mp.entropy_penalty()

    def loss(self, y_hat: torch.Tensor, y: torch.Tensor,
             lam_sm: float = 0.01, lam_sp: float = 0.001) -> torch.Tensor:
        """式 (10)：J = 1/(3|ℬ|) Σ_t Σ_j (ỹ − ŷ)² + Ω_φ + Ω_α。"""
        return F.mse_loss(y_hat, y) + self.regularization(lam_sm, lam_sp)

    # ================================================================== 参数分组与计数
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
        """模型本身的全部参数（不含适配器），共 3,263 个。"""
        return [p for group in self.parameter_groups().values() for p in group]

    def backbone_parameters(self) -> List[nn.Parameter]:
        """Θ：除增益外的全部参数（符号表）。"""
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

    # ================================================================== 适配器（表 2）
    def enable_ia3(self) -> nn.Parameter:
        """(IA)³ 式适配器：ℓ_v ∈ R^d，初值为 1，共 14 × 32 = 448 个参数。"""
        self.ia3_scale = nn.Parameter(torch.ones(self.n_nodes, self.d, device=self.mp.c.device,
                                                 dtype=self.mp.c.dtype))
        return self.ia3_scale

    def enable_lora(self, rank: int, scope: str = "edge", generator: Optional[torch.Generator] = None):
        """LoRA（第 3.2(4) 节）。

        scope='edge'：ΔC = U Vᵀ，作用于堆叠的耦合矩阵 C ∈ R^{38×32}，参数 70r。
        scope='all' ：另加 ΔB = U_B V_Bᵀ（B ∈ R^{32×11}）与 ΔW1 = U_W V_Wᵀ（W1 ∈ R^{32×32}），共 177r。
        U 因子初值为零，所以启用时模型输出不变。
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
        return (self.lora["B_U"] @ self.lora["B_V"].T).T                # ΔB ∈ R^{32×11}，转置为 (11, 32)

    def _delta_w1(self) -> Optional[torch.Tensor]:
        if "W_U" not in self.lora:
            return None
        return self.lora["W_U"] @ self.lora["W_V"].T                    # (32, 32)

    def extra_repr(self) -> str:
        return (f"d={self.d}, M={self.M}, L={self.L}, K={self.K}, T_in={self.T_in}, "
                f"n_edges={self.mp.n_edges}, impl='{self.impl}'")
