"""Compose nonlinear scalar responses from sparse region-pair motion."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.boundary_motion import (
    BoundaryMotionField,
    BoundaryMotionGradientSample,
    BoundaryMotionHessianSample,
    BoundaryMotionSample,
)
from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    sum_indexed_scalar_hessian_samples,
    sum_indexed_scalar_samples,
    sum_indexed_scalar_values,
)
from typing import Protocol


class BoundaryPairResponse(Protocol):
    """Complete scalar contribution for sparse boundary-pair records."""

    def sample(
        self, positions: np.ndarray, motion: BoundaryMotionSample
    ) -> np.ndarray: ...

    def sample_with_gradient(
        self, positions: np.ndarray, motion: BoundaryMotionGradientSample
    ) -> ScalarSample: ...

    def sample_with_hessian(
        self, positions: np.ndarray, motion: BoundaryMotionHessianSample
    ) -> ScalarHessianSample: ...


@dataclass(frozen=True, slots=True)
class BoundaryResponseField:
    """Reduce one complete response object into the corresponding queries."""

    motion: BoundaryMotionField
    response: BoundaryPairResponse

    def sample(self, positions: np.ndarray) -> np.ndarray:
        query_points = np.asarray(positions, dtype=np.float64)
        result = np.empty(len(query_points), dtype=np.float64)
        for start in range(0, len(query_points), 1024):
            stop = min(start + 1024, len(query_points))
            block = query_points[start:stop]
            result[start:stop] = self.sample_from_motion(
                block, self.motion.sample(block)
            )
        result.setflags(write=False)
        return result

    def sample_from_motion(
        self, positions: np.ndarray, motion: BoundaryMotionSample
    ) -> np.ndarray:
        query_points = np.asarray(positions, dtype=np.float64)
        contributions = (
            self.response.sample(query_points, motion)
            if len(motion.query_indices) > 0
            else np.empty(0, dtype=np.float64)
        )
        return sum_indexed_scalar_values(
            motion.query_indices, contributions, len(query_points)
        )

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        query_points = np.asarray(positions, dtype=np.float64)
        values = np.empty(len(query_points), dtype=np.float64)
        gradients = np.empty((len(query_points), 3), dtype=np.float64)
        for start in range(0, len(query_points), 1024):
            stop = min(start + 1024, len(query_points))
            block = query_points[start:stop]
            sample = self.sample_from_motion_with_gradient(
                block, self.motion.sample_with_gradient(block)
            )
            values[start:stop] = sample.values
            gradients[start:stop] = sample.gradients
        return ScalarSample(values, gradients)

    def sample_from_motion_with_gradient(
        self, positions: np.ndarray, motion: BoundaryMotionGradientSample
    ) -> ScalarSample:
        contributions = self.response.sample_with_gradient(positions, motion)
        return sum_indexed_scalar_samples(
            motion.sample.query_indices, contributions, len(positions)
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        query_points = np.asarray(positions, dtype=np.float64)
        values = np.empty(len(query_points), dtype=np.float64)
        gradients = np.empty((len(query_points), 3), dtype=np.float64)
        hessians = np.empty((len(query_points), 3, 3), dtype=np.float64)
        for start in range(0, len(query_points), 1024):
            stop = min(start + 1024, len(query_points))
            block = query_points[start:stop]
            sample = self.sample_from_motion_with_hessian(
                block, self.motion.sample_with_hessian(block)
            )
            values[start:stop] = sample.values
            gradients[start:stop] = sample.gradients
            hessians[start:stop] = sample.hessians
        return ScalarHessianSample(values, gradients, hessians)

    def sample_from_motion_with_hessian(
        self, positions: np.ndarray, motion: BoundaryMotionHessianSample
    ) -> ScalarHessianSample:
        contributions = self.response.sample_with_hessian(positions, motion)
        return sum_indexed_scalar_hessian_samples(
            motion.query_indices, contributions, len(positions)
        )
