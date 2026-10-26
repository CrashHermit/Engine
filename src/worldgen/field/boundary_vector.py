"""Compose algebraic region overlap with selected region vector fields."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.worldgen.field.differential import VectorHessianSample, VectorSample
from src.worldgen.field.region_overlap import RegionOverlapField, RegionOverlapSample


class RegionVectorSource(Protocol):
    """Region-indexed Cartesian vector field and its source derivatives."""

    def sample_regions(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> np.ndarray: ...

    def sample_regions_with_jacobian(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> VectorSample: ...

    def sample_regions_with_hessian(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> VectorHessianSample: ...


@dataclass(frozen=True, slots=True)
class BoundaryVectorSample:
    """Sparse per-query region interactions and their paired vectors."""

    query_indices: np.ndarray
    region_pairs: np.ndarray
    influence: np.ndarray
    vectors: np.ndarray
    plane_distance: np.ndarray
    normals: np.ndarray


@dataclass(frozen=True, slots=True)
class BoundaryVectorJacobianSample:
    """Paired vectors/normals and their source Jacobians."""

    sample: BoundaryVectorSample
    jacobians: np.ndarray
    normal_jacobians: np.ndarray

    def __post_init__(self) -> None:
        self.jacobians.setflags(write=False)
        self.normal_jacobians.setflags(write=False)


@dataclass(frozen=True, slots=True)
class BoundaryVectorHessianSample:
    """Paired vectors and normals with source Jacobians and Hessians."""

    sample: BoundaryVectorSample
    jacobians: np.ndarray
    hessians: np.ndarray
    normal_jacobians: np.ndarray
    normal_hessians: np.ndarray

    def __post_init__(self) -> None:
        for values in (
            self.jacobians,
            self.hessians,
            self.normal_jacobians,
            self.normal_hessians,
        ):
            values.setflags(write=False)


def _unique_region_requests(
    overlap: RegionOverlapSample,
) -> tuple[np.ndarray, np.ndarray]:
    requests = np.empty((2 * len(overlap.query_indices), 2), dtype=np.int64)
    requests[:, 0] = np.repeat(overlap.query_indices, 2)
    requests[:, 1] = overlap.region_pairs.reshape(-1)
    return np.unique(requests, axis=0, return_inverse=True)


def _vector_sample(
    overlap: RegionOverlapSample, vectors: np.ndarray
) -> BoundaryVectorSample:
    for values in (
        overlap.query_indices,
        overlap.region_pairs,
        overlap.influence,
        vectors,
        overlap.plane_distance,
        overlap.normals,
    ):
        values.setflags(write=False)
    return BoundaryVectorSample(
        overlap.query_indices,
        overlap.region_pairs,
        overlap.influence,
        vectors,
        overlap.plane_distance,
        overlap.normals,
    )


@dataclass(frozen=True, slots=True)
class BoundaryVectorField:
    """Evaluate region vectors selected by continuous pair overlap."""

    overlap: RegionOverlapField
    vectors: RegionVectorSource

    def sample(self, positions: np.ndarray) -> BoundaryVectorSample:
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_overlap(points, self.overlap.sample(points))

    def sample_from_overlap(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryVectorSample:
        points = np.asarray(positions, dtype=np.float64)
        if len(overlap.query_indices) == 0:
            vectors = np.empty((0, 2, 3), dtype=np.float64)
        else:
            requests, inverse = _unique_region_requests(overlap)
            vectors = self.vectors.sample_regions(
                points[requests[:, 0]], requests[:, 1]
            )
            vectors = vectors[inverse].reshape((-1, 2, 3))
        return _vector_sample(overlap, vectors)

    def sample_with_jacobian(
        self, positions: np.ndarray
    ) -> BoundaryVectorJacobianSample:
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_overlap_with_jacobian(
            points, self.overlap.sample(points)
        )

    def sample_from_overlap_with_jacobian(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryVectorJacobianSample:
        points = np.asarray(positions, dtype=np.float64)
        if len(overlap.query_indices) == 0:
            vectors = np.empty((0, 2, 3), dtype=np.float64)
            jacobians = np.empty((0, 2, 3, 3), dtype=np.float64)
        else:
            requests, inverse = _unique_region_requests(overlap)
            sample = self.vectors.sample_regions_with_jacobian(
                points[requests[:, 0]], requests[:, 1]
            )
            vectors = sample.values[inverse].reshape((-1, 2, 3))
            jacobians = sample.jacobians[inverse].reshape((-1, 2, 3, 3))
        return BoundaryVectorJacobianSample(
            _vector_sample(overlap, vectors),
            jacobians,
            np.zeros((len(vectors), 3, 3), dtype=np.float64),
        )

    def sample_with_hessian(self, positions: np.ndarray) -> BoundaryVectorHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_overlap_with_hessian(
            points, self.overlap.sample(points)
        )

    def sample_from_overlap_with_hessian(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryVectorHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        if len(overlap.query_indices) == 0:
            vectors = np.empty((0, 2, 3), dtype=np.float64)
            jacobians = np.empty((0, 2, 3, 3), dtype=np.float64)
            hessians = np.empty((0, 2, 3, 3, 3), dtype=np.float64)
        else:
            requests, inverse = _unique_region_requests(overlap)
            sample = self.vectors.sample_regions_with_hessian(
                points[requests[:, 0]], requests[:, 1]
            )
            vectors = sample.values[inverse].reshape((-1, 2, 3))
            jacobians = sample.jacobians[inverse].reshape((-1, 2, 3, 3))
            hessians = sample.hessians[inverse].reshape((-1, 2, 3, 3, 3))
        count = len(vectors)
        return BoundaryVectorHessianSample(
            _vector_sample(overlap, vectors),
            jacobians,
            hessians,
            np.zeros((count, 3, 3), dtype=np.float64),
            np.zeros((count, 3, 3, 3), dtype=np.float64),
        )
