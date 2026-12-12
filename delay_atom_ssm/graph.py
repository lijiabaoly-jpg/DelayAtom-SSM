"""
过程图定义（手稿第 2.1 节、表 1）。

14 个节点分三类：
  E  4 个外生输入（热风温度、冷风风量、富氧率、喷煤速率）
  I  7 个中间过程变量（冷风压力、热风压力、压差、理论燃烧温度、荒煤气温度、炉喉温度、透指）
  G  3 个煤气目标（CO、CO2、GUR）
E 与 I 构成观测集 V_x（11 个节点，带测量）；G 构成潜在集 V_y：图的输出节点，没有任何测量输入，
分析仪读数只作训练标签与评估。

19 条物理连接 e0–e18（表 1）各实例化为两条有向边：列出方向（→）与反向（←），共 38 条，
每条有向边有自己的时延核与增益。有向边的排列顺序：下标 0–18 为 e0→…e18→，下标 19–37 为 e0←…e18←。
"""
from typing import List, Sequence, Set, Tuple

import torch

NODE_NAMES: Tuple[str, ...] = (
    "blast_temperature",                   # 0  E  热风温度
    "blast_volume",                        # 1  E  冷风风量
    "o2_enrichment",                       # 2  E  富氧率
    "coal_injection_rate",                 # 3  E  喷煤速率
    "cold_blast_pressure",                 # 4  I  冷风压力
    "hot_blast_pressure",                  # 5  I  热风压力
    "pressure_difference",                 # 6  I  压差
    "theoretical_combustion_temperature",  # 7  I  理论燃烧温度
    "raw_gas_temperature",                 # 8  I  荒煤气温度
    "throat_temperature",                  # 9  I  炉喉温度
    "permeability_index",                  # 10 I  透指
    "CO",                                  # 11 G
    "CO2",                                 # 12 G
    "GUR",                                 # 13 G  煤气利用率 = CO2 / (CO + CO2)
)
NODE_NAMES_ZH: Tuple[str, ...] = (
    "热风温度", "冷风风量", "富氧率", "喷煤速率", "冷风压力", "热风压力", "压差",
    "理论燃烧温度", "荒煤气温度", "炉喉温度", "透指", "CO", "CO2", "煤气利用率",
)
NODE_TYPES: Tuple[str, ...] = ("E",) * 4 + ("I",) * 7 + ("G",) * 3

N_NODES = 14
OBSERVED_NODES: Tuple[int, ...] = tuple(range(11))  # V_x，模型输入只来自这些节点
GAS_NODES: Tuple[int, ...] = (11, 12, 13)           # V_y，输出节点 o_j，顺序为 CO、CO2、GUR
GAS_NAMES: Tuple[str, ...] = ("CO", "CO2", "GUR")
N_OBSERVED = len(OBSERVED_NODES)

# 表 1：19 条物理连接（列出方向），(源节点, 目标节点)
CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (1, 4),    # e0  冷风风量 → 冷风压力
    (1, 6),    # e1  冷风风量 → 压差
    (1, 5),    # e2  冷风风量 → 热风压力
    (0, 7),    # e3  热风温度 → 理论燃烧温度
    (2, 7),    # e4  富氧率 → 理论燃烧温度
    (3, 7),    # e5  喷煤速率 → 理论燃烧温度
    (7, 8),    # e6  理论燃烧温度 → 荒煤气温度
    (7, 11),   # e7  理论燃烧温度 → CO
    (7, 12),   # e8  理论燃烧温度 → CO2
    (2, 11),   # e9  富氧率 → CO
    (2, 12),   # e10 富氧率 → CO2
    (1, 11),   # e11 冷风风量 → CO
    (3, 11),   # e12 喷煤速率 → CO
    (3, 12),   # e13 喷煤速率 → CO2
    (6, 10),   # e14 压差 → 透指
    (10, 11),  # e15 透指 → CO
    (8, 9),    # e16 荒煤气温度 → 炉喉温度
    (11, 13),  # e17 CO → GUR
    (12, 13),  # e18 CO2 → GUR
)
N_CONNECTIONS = len(CONNECTIONS)
N_EDGES = 2 * N_CONNECTIONS  # 38


def directed_edges() -> List[Tuple[int, int]]:
    """38 条有向边：下标 i 为 e_i 的列出方向，下标 i + 19 为 e_i 的反向。"""
    forward = list(CONNECTIONS)
    reverse = [(v, u) for (u, v) in CONNECTIONS]
    return forward + reverse


def edge_labels() -> List[str]:
    """与 directed_edges() 同序的标签，如 'e16→'、'e16←'（与图 11、图 12 的写法一致）。"""
    return [f"e{i}→" for i in range(N_CONNECTIONS)] + [f"e{i}←" for i in range(N_CONNECTIONS)]


def edge_index_tensor() -> torch.Tensor:
    """(38, 2) 的 LongTensor，每行为 [源节点, 目标节点]。"""
    return torch.tensor(directed_edges(), dtype=torch.long)


def _check_edges(edges: Sequence[Tuple[int, int]]) -> None:
    pairs = set()
    for u, v in edges:
        if u == v:
            raise ValueError(f"self loop ({u}, {v}) is not allowed")
        if (u, v) in pairs:
            raise ValueError(f"duplicate directed edge ({u}, {v})")
        pairs.add((u, v))


def nonzero_state_nodes(K: int, edges: Sequence[Tuple[int, int]] = None,
                        observed: Sequence[int] = OBSERVED_NODES) -> List[Set[int]]:
    """第 k 步（k = 0..K）状态可能非零的节点集合。

    第 0 步只有观测节点被自身测量驱动；第 k 步的状态还接收由第 k−1 步状态算出的消息（式 (6)–(7)）。
    """
    edges = directed_edges() if edges is None else list(edges)
    sets = [set(observed)]
    for _ in range(K):
        prev = sets[-1]
        sets.append(set(observed) | {v for (u, v) in edges if u in prev})
    return sets


def influencing_nodes(K: int, edges: Sequence[Tuple[int, int]] = None,
                      outputs: Sequence[int] = GAS_NODES) -> List[Set[int]]:
    """第 k 步（k = 0..K）的状态能影响最终输出 z^{(K)}_{o_j} 的节点集合。

    第 k 步的状态只经第 k+1 步的消息传出（式 (6)），状态在步与步之间没有自环，
    所以第 k 步节点 v 影响输出，当且仅当存在从 v 出发、恰好 K−k 条边、终点为输出节点的游走。
    """
    edges = directed_edges() if edges is None else list(edges)
    sets = [set(outputs)]
    for _ in range(K):
        nxt = sets[0]
        sets.insert(0, {u for (u, v) in edges if v in nxt})
    return sets


def effective_edge_mask(K: int = 3, edges: Sequence[Tuple[int, int]] = None,
                        observed: Sequence[int] = OBSERVED_NODES,
                        outputs: Sequence[int] = GAS_NODES) -> List[bool]:
    """每条有向边的增益能否影响估计值（手稿第 2.4 节末段）。

    边 (u, v) 的增益在第 k 步起作用，当且仅当 u 在第 k−1 步状态非零且 v 在第 k 步能影响输出。
    K = 3 时，38 条中只有 e16 的列出方向（荒煤气温度 → 炉喉温度）为 False。
    """
    edges = directed_edges() if edges is None else list(edges)
    _check_edges(edges)
    nz = nonzero_state_nodes(K, edges, observed)
    inf = influencing_nodes(K, edges, outputs)
    mask = []
    for (u, v) in edges:
        mask.append(any(u in nz[k - 1] and v in inf[k] for k in range(1, K + 1)))
    return mask


def required_window(K: int = 3, L: int = 180, T0: int = 64) -> int:
    """式 (9)：T_in = K (L − 1) + T0。默认 601 min。"""
    return K * (L - 1) + T0
