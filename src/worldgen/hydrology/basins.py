"""Opt-in basin storage and overflow on a sampled terrain graph."""

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True, slots=True)
class BasinFlow:
    water_depth_m: np.ndarray
    downstream: np.ndarray
    routed_volume_m3: np.ndarray
    ocean_export_m3: float


def solve_basin_flow(
    elevation_m: np.ndarray,
    neighbors: csr_matrix,
    area_m2: np.ndarray,
    ocean: np.ndarray,
    *,
    runoff_m: float,
) -> BasinFlow:
    """Route cumulative runoff on a symmetric graph connected to ocean outlets.

    Ocean outlets have a water level of zero. Volumes are totals, not flow rates.
    """
    filled = elevation_m.copy()
    parent = np.full(len(filled), -1, dtype=np.intp)
    rank = np.full(len(filled), -1, dtype=np.intp)
    seen = ocean.copy()
    queue = [(0.0, int(j)) for j in np.flatnonzero(ocean)]
    heapq.heapify(queue)
    order = []
    while queue:
        level, j = heapq.heappop(queue)
        rank[j] = len(order)
        order.append(j)
        for k in neighbors.indices[neighbors.indptr[j] : neighbors.indptr[j + 1]]:
            if not seen[k]:
                seen[k] = True
                filled[k] = max(level, elevation_m[k])
                parent[k] = j
                heapq.heappush(queue, (filled[k], int(k)))
    if len(order) != len(filled):
        raise ValueError("Every terrain component needs an ocean outlet")

    ponded = np.flatnonzero(filled > elevation_m)
    count, labels = connected_components(neighbors[ponded][:, ponded], directed=False)
    basin_id = np.full(len(filled), -1, dtype=np.intp)
    basin_id[ponded] = labels
    # shortcut: adjacent flooded depressions share storage; use a hierarchy for nested spill events.
    members = np.split(
        ponded[np.argsort(labels, kind="stable")], np.cumsum(np.bincount(labels))[:-1]
    )[:count]
    roots = [m[rank[m].argmin()] for m in members]
    volume = runoff_m * area_m2
    volume[ocean] = 0
    depth = np.zeros(len(filled))
    routed = np.zeros(len(filled))
    export = 0.0
    for j in reversed(order):
        amount = volume[j]
        if ocean[j]:
            export += amount
            continue
        k = basin_id[j]
        if k >= 0:
            root = roots[k]
            if j != root:
                volume[root] += amount
                parent[j] = root
                continue
            m = members[k]
            floor = elevation_m[m]
            cap_depth = filled[m] - floor
            capacity = np.dot(cap_depth, area_m2[m])
            if amount >= capacity:
                depth[m] = cap_depth
                amount -= capacity
            elif amount > 0:
                lower, upper = floor.min(), filled[m].max()
                for _ in range(40):
                    level = (lower + upper) / 2
                    candidate = np.clip(level - floor, 0, cap_depth)
                    if np.dot(candidate, area_m2[m]) < amount:
                        lower = level
                    else:
                        upper = level
                depth[m] = np.clip((lower + upper) / 2 - floor, 0, cap_depth)
                amount = 0.0
        else:
            adjacent = neighbors.indices[neighbors.indptr[j] : neighbors.indptr[j + 1]]
            downhill = adjacent[
                (rank[adjacent] < rank[j]) & (elevation_m[adjacent] < elevation_m[j])
            ]
            if len(downhill):
                parent[j] = downhill[elevation_m[downhill].argmin()]
        routed[j] = amount
        volume[parent[j]] += amount
    for values in (depth, parent, routed):
        values.setflags(write=False)
    return BasinFlow(depth, parent, routed, export)
