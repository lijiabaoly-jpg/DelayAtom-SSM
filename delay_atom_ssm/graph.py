"""Fixed process graph for blast furnace soft sensing (Table 1).

Four exogenous inputs and seven intermediate variables supply measurements.
CO, CO2, and gas utilization are latent output nodes. Each of the 19 physical
connections provides two directed information channels with separate kernels
and gains. The first 19 entries follow Table 1 and the next 19 reverse them."""

from typing import List, Sequence, Set, Tuple

import torch

NODE_NAMES: Tuple[str, ...] = (
    "blast_temperature",                   # 0  E  blast temperature
    "blast_volume",                        # 1  E  blast volume
    "o2_enrichment",                       # 2  E  o2 enrichment
    "coal_injection_rate",                 # 3  E  coal injection rate
    "cold_blast_pressure",                 # 4  I  cold blast pressure
    "hot_blast_pressure",                  # 5  I  hot blast pressure
    "pressure_difference",                 # 6  I  pressure difference
    "theoretical_combustion_temperature",  # 7  I  theoretical combustion temperature
    "raw_gas_temperature",                 # 8  I  raw gas temperature
    "throat_temperature",                  # 9  I  throat temperature
    "permeability_index",                  # 10 I  permeability index
    "CO",                                  # 11 G
    "CO2",                                 # 12 G
    "GUR",                                 # 13 G  GUR = CO2 / (CO + CO2)
)

NODE_TYPES: Tuple[str, ...] = ("E",) * 4 + ("I",) * 7 + ("G",) * 3

N_NODES = 14
OBSERVED_NODES: Tuple[int, ...] = tuple(range(11))  # Only these nodes receive measurements.
GAS_NODES: Tuple[int, ...] = (11, 12, 13)           # Output order: CO, CO2, GUR
GAS_NAMES: Tuple[str, ...] = ("CO", "CO2", "GUR")
N_OBSERVED = len(OBSERVED_NODES)

# Physical connections in Table 1, in (source, destination) order
CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (1, 4),    # e0  blast volume → cold blast pressure
    (1, 6),    # e1  blast volume → pressure difference
    (1, 5),    # e2  blast volume → hot blast pressure
    (0, 7),    # e3  blast temperature → theoretical combustion temperature
    (2, 7),    # e4  o2 enrichment → theoretical combustion temperature
    (3, 7),    # e5  coal injection rate → theoretical combustion temperature
    (7, 8),    # e6  theoretical combustion temperature → raw gas temperature
    (7, 11),   # e7  theoretical combustion temperature → CO
    (7, 12),   # e8  theoretical combustion temperature → CO2
    (2, 11),   # e9  o2 enrichment → CO
    (2, 12),   # e10 o2 enrichment → CO2
    (1, 11),   # e11 blast volume → CO
    (3, 11),   # e12 coal injection rate → CO
    (3, 12),   # e13 coal injection rate → CO2
    (6, 10),   # e14 pressure difference → permeability index
    (10, 11),  # e15 permeability index → CO
    (8, 9),    # e16 raw gas temperature → throat temperature
    (11, 13),  # e17 CO → GUR
    (12, 13),  # e18 CO2 → GUR
)
N_CONNECTIONS = len(CONNECTIONS)
N_EDGES = 2 * N_CONNECTIONS  # 38


def directed_edges() -> List[Tuple[int, int]]:
    """List the 19 forward edges followed by their reverse counterparts."""
    forward = list(CONNECTIONS)
    reverse = [(v, u) for (u, v) in CONNECTIONS]
    return forward + reverse


def edge_labels() -> List[str]:
    """Return directional labels in the same order as directed_edges()."""
    return [f"e{i}→" for i in range(N_CONNECTIONS)] + [f"e{i}←" for i in range(N_CONNECTIONS)]


def edge_index_tensor() -> torch.Tensor:
    """Return a long tensor of (source, destination) pairs with shape (38, 2)."""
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
    """Return the nodes that can have nonzero states at each step.

    Observed nodes receive local inputs at every step. Other nodes require
    a message from a node with a potentially nonzero previous state.
    """
    edges = directed_edges() if edges is None else list(edges)
    sets = [set(observed)]
    for _ in range(K):
        prev = sets[-1]
        sets.append(set(observed) | {v for (u, v) in edges if u in prev})
    return sets


def influencing_nodes(K: int, edges: Sequence[Tuple[int, int]] = None,
                      outputs: Sequence[int] = GAS_NODES) -> List[Set[int]]:
    """Find nodes whose states at each step can affect the final outputs.

    A state at step k must reach an output in exactly K - k edges because
    information crosses propagation steps only through messages.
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
    """Identify edges on walks from observed nodes to outputs within K steps.

    At step k, the source must be reachable at step k - 1 and the receiver
    must be able to influence a final output. For K = 3, only the forward
    edge e16 (raw gas temperature to throat temperature) is inactive.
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
    """Compute the window length in minutes, including recurrence warm-up (Eq. 9)."""
    return K * (L - 1) + T0
