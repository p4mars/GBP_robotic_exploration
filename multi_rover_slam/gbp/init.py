from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np

from cslam_bridge.evaluate import umeyama
from .factors import ObservationFactor
from .lie import inv


def observed_point(
    f: ObservationFactor
    ) -> np.ndarray:    # (3,) where the point is, as a 3D point in camera i's frame
    """Measured point in the observer's camera frame from (u, v, range)."""
    ray = np.linalg.inv(f.K) @ np.array([f.z[0], f.z[1], 1.0])
    return f.z[2] * ray / np.linalg.norm(ray)

def pairwise_transforms(
    factors: list,
    min_obs: int = 5
    ) -> dict[tuple[int, int], tuple[np.ndarray, int]]:
    """(i, j) -> (T_ji = F_j^-1 F_i, number of observations)."""
    a, b = defaultdict(list), defaultdict(list)
    for f in factors:
        a[f.i, f.j].append((f.c_i @ np.append(observed_point(f), 1.0))[:3])   # in odom_i
        b[f.i, f.j].append((f.c_j @ np.append(f.o_j, 1.0))[:3])               # in odom_j
    return {
        k: (umeyama(np.array(a[k]), np.array(b[k])), len(a[k])) 
        for k in a 
        if len(a[k]) >= min_obs
        }

def initialize(
    factors: list[ObservationFactor],   # all observation factors
    n_rovers: int,                      # amount of rovers
    min_obs: int = 5                    # Pairs with fewer observations are ignored
    ) -> list[np.ndarray | None]:
    """
    Initial frame F_i (odom_i -> shared frame) per rover; the shared frame is rover 0's odom frame.
    Rovers that no chain of observations connects to rover 0 get None.
    """
    pairs = pairwise_transforms(factors, min_obs)          # (i, j) -> (T_ji, n_obs)

    # Undirected graph: for each rover, the edges it can propagate a frame along.
    neighbors: dict[int, list[tuple[int, np.ndarray, int]]] = defaultdict(list)
    for (i, j), (T_ji, n_obs) in pairs.items():
        neighbors[i].append((j, inv(T_ji), n_obs))         # known F_i -> F_j = F_i @ inv(T_ji)
        neighbors[j].append((i, T_ji, n_obs))              # known F_j -> F_i = F_j @ T_ji

    F: list[np.ndarray | None] = [None] * n_rovers
    F[0] = np.eye(4)
    heap: list[tuple[int, int, int, int]] = []             # (-n_obs, tie_breaker, from, to)
    counter = 0

    def push_edges(k: int) -> None:
        nonlocal counter
        for other, _, n_obs in neighbors[k]:
            if F[other] is None:
                heapq.heappush(heap, (-n_obs, counter, k, other))
                counter += 1

    push_edges(0)
    while heap:
        _, _, src, dst = heapq.heappop(heap)
        if F[dst] is not None:                             # already reached via a better edge
            continue
        T_rel = next(T for other, T, _ in neighbors[src] if other == dst)
        F[dst] = F[src] @ T_rel
        push_edges(dst)

    unreached = [k for k in range(n_rovers) if F[k] is None]
    if unreached:
        print(f"initialize: rovers {unreached} not connected to rover 0 by observations")

    # F: one 4×4 pose per rover, or None if the rover is unreached
    return F