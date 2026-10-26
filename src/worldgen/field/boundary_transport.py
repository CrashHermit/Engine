"""Transport paired boundary vectors and normals through a coordinate map."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.boundary_vector import (
    BoundaryVectorField,
    BoundaryVectorHessianSample,
    BoundaryVectorJacobianSample,
    BoundaryVectorSample,
)
from src.worldgen.field.differential import (
    VectorHessianSample,
    VectorSample,
    VectorThirdDerivativeSample,
)
from src.worldgen.field.protocols import ThirdOrderCoordinateField
from src.worldgen.field.region_overlap import RegionOverlapField, RegionOverlapSample
from src.worldgen.geometry.differential import (
    pushforward_normal_hessians,
    pushforward_normal_jacobians,
    pushforward_normals,
    pushforward_vector_hessians,
    pushforward_vector_jacobians,
)


@dataclass(frozen=True, slots=True)
class TransportedBoundaryVectorField:
    """Evaluate source pair fields, transporting vectors and normals to world frame."""

    source: BoundaryVectorField
    source_to_world: ThirdOrderCoordinateField

    @property
    def overlap(self) -> RegionOverlapField:
        return self.source.overlap

    def sample(self, positions: np.ndarray) -> BoundaryVectorSample:
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_overlap(points, self.overlap.sample(points))

    def sample_from_overlap(
        self,
        positions: np.ndarray,
        overlap: RegionOverlapSample,
        *,
        transformation: VectorSample | None = None,
    ) -> BoundaryVectorSample:
        points = np.asarray(positions, dtype=np.float64)
        mapping = (
            self.source_to_world.sample_with_jacobian(points)
            if transformation is None
            else transformation
        )
        source_sample = self.source.sample_from_overlap(points, overlap)
        pair_jacobians = mapping.jacobians[overlap.query_indices]
        vectors = np.einsum("nij,nkj->nki", pair_jacobians, source_sample.vectors)
        normals = pushforward_normals(source_sample.normals, pair_jacobians)
        vectors.setflags(write=False)
        normals.setflags(write=False)
        return BoundaryVectorSample(
            source_sample.query_indices,
            source_sample.region_pairs,
            source_sample.influence,
            vectors,
            source_sample.plane_distance,
            normals,
        )

    def sample_with_jacobian(
        self, positions: np.ndarray
    ) -> BoundaryVectorJacobianSample:
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_overlap_with_jacobian(
            points, self.overlap.sample(points)
        )

    def sample_from_overlap_with_jacobian(
        self,
        positions: np.ndarray,
        overlap: RegionOverlapSample,
        *,
        transformation: VectorHessianSample | None = None,
    ) -> BoundaryVectorJacobianSample:
        points = np.asarray(positions, dtype=np.float64)
        mapping = (
            self.source_to_world.sample_with_hessian(points)
            if transformation is None
            else transformation
        )
        source_sample = self.source.sample_from_overlap_with_jacobian(points, overlap)
        pair_jacobians = mapping.jacobians[overlap.query_indices]
        pair_hessians = mapping.hessians[overlap.query_indices]
        vectors = np.einsum(
            "nij,nkj->nki", pair_jacobians, source_sample.sample.vectors
        )
        normals = pushforward_normals(source_sample.sample.normals, pair_jacobians)
        vector_jacobians = pushforward_vector_jacobians(
            source_sample.sample.vectors,
            source_sample.jacobians,
            pair_jacobians,
            pair_hessians,
        )
        normal_jacobians = pushforward_normal_jacobians(
            source_sample.sample.normals,
            source_sample.normal_jacobians,
            pair_jacobians,
            pair_hessians,
        )
        sample = BoundaryVectorSample(
            source_sample.sample.query_indices,
            source_sample.sample.region_pairs,
            source_sample.sample.influence,
            vectors,
            source_sample.sample.plane_distance,
            normals,
        )
        for values in (vectors, normals, vector_jacobians, normal_jacobians):
            values.setflags(write=False)
        return BoundaryVectorJacobianSample(sample, vector_jacobians, normal_jacobians)

    def sample_with_hessian(self, positions: np.ndarray) -> BoundaryVectorHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_overlap_with_hessian(
            points, self.overlap.sample(points)
        )

    def sample_from_overlap_with_hessian(
        self,
        positions: np.ndarray,
        overlap: RegionOverlapSample,
        *,
        transformation: VectorThirdDerivativeSample | None = None,
    ) -> BoundaryVectorHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        mapping = (
            self.source_to_world.sample_with_third_derivatives(points)
            if transformation is None
            else transformation
        )
        source = self.source.sample_from_overlap_with_hessian(points, overlap)
        indices = overlap.query_indices
        pair_jacobians = mapping.jacobians[indices]
        pair_hessians = mapping.hessians[indices]
        pair_thirds = mapping.third_derivatives[indices]
        vectors = np.einsum("nij,nkj->nki", pair_jacobians, source.sample.vectors)
        normals = pushforward_normals(source.sample.normals, pair_jacobians)
        vector_jacobians = pushforward_vector_jacobians(
            source.sample.vectors, source.jacobians, pair_jacobians, pair_hessians
        )
        vector_hessians = pushforward_vector_hessians(
            source.sample.vectors,
            source.jacobians,
            source.hessians,
            pair_jacobians,
            pair_hessians,
            pair_thirds,
        )
        normal_jacobians = pushforward_normal_jacobians(
            source.sample.normals,
            source.normal_jacobians,
            pair_jacobians,
            pair_hessians,
        )
        normal_hessians = pushforward_normal_hessians(
            source.sample.normals,
            source.normal_jacobians,
            source.normal_hessians,
            pair_jacobians,
            pair_hessians,
            pair_thirds,
        )
        sample = BoundaryVectorSample(
            source.sample.query_indices,
            source.sample.region_pairs,
            source.sample.influence,
            vectors,
            source.sample.plane_distance,
            normals,
        )
        for values in (
            vectors,
            normals,
            vector_jacobians,
            vector_hessians,
            normal_jacobians,
            normal_hessians,
        ):
            values.setflags(write=False)
        return BoundaryVectorHessianSample(
            sample, vector_jacobians, vector_hessians, normal_jacobians, normal_hessians
        )
