"""Iterate runoff and sediment transport without changing the source height field."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from src.worldgen.hydrology.basins import solve_basin_flow


@dataclass(frozen=True, slots=True)
class ErosionAdjustment:
    """Signed height change in meters, sampled at unit-sphere positions."""

    samples: cKDTree
    changes_m: np.ndarray
    support_radius: float

    def sample(self, positions: np.ndarray) -> np.ndarray:
        points = cKDTree(positions)
        pairs = points.sparse_distance_matrix(
            self.samples, self.support_radius, output_type="coo_matrix"
        )
        distance = pairs.data / self.support_radius
        weights = (1 - distance) ** 4 * (1 + 4 * distance)
        totals = np.bincount(pairs.row, weights, minlength=len(positions))
        if np.any(totals == 0):
            raise ValueError("Query lies outside the erosion samples' support")
        return (
            np.bincount(
                pairs.row, weights * self.changes_m[pairs.col], minlength=len(positions)
            )
            / totals
        )


def solve_erosion(
    positions: np.ndarray,
    elevation_m: np.ndarray,
    neighbors: csr_matrix,
    area_m2: np.ndarray,
    ocean: np.ndarray,
    *,
    radius_m: float,
    support_radius: float,
    runoff_m: float = 10.0,
    passes: int = 5,
) -> ErosionAdjustment:
    """Run the basin-driven preview model and return its cumulative height change."""
    height = elevation_m.astype(float, copy=True)
    volume_scale = np.median(area_m2) * 10.0
    for _ in range(passes):
        flow = solve_basin_flow(height, neighbors, area_m2, ocean, runoff_m=runoff_m)
        target = flow.downstream
        sources = np.flatnonzero(target >= 0)
        pending = np.bincount(target[sources], minlength=len(height))
        ready = deque(np.flatnonzero(pending == 0))
        sediment = np.zeros(len(height))
        change = np.zeros(len(height))
        while ready:
            j = ready.popleft()
            k = target[j]
            if k < 0:
                continue  # The ocean is an export boundary, not a sediment bed.
            pending[k] -= 1
            if pending[k] == 0:
                ready.append(k)
            capacity_m = 0.0
            # Basin aggregation links carry water to a spill node, not along a channel.
            adjacent = neighbors.indices[neighbors.indptr[j] : neighbors.indptr[j + 1]]
            if (
                flow.water_depth_m[j] < 0.1
                and flow.routed_volume_m3[j] > 0
                and k in adjacent
            ):
                distance_m = radius_m * np.linalg.norm(positions[j] - positions[k])
                slope = max((height[j] - height[k]) / distance_m, 0.0)
                runoff = flow.routed_volume_m3[j] / volume_scale
                capacity_m = min(85.0, 5 * np.sqrt(runoff) * min(slope / 0.012, 3))
            change[j] = max(sediment[j] / area_m2[j] - capacity_m, -38.0)
            sediment[k] += sediment[j] - change[j] * area_m2[j]
        height += change
    changes = height - elevation_m
    changes.setflags(write=False)
    return ErosionAdjustment(
        cKDTree(positions, copy_data=True), changes, support_radius
    )
