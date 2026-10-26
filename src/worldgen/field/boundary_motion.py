"""Per-pair Cartesian motion components at overlapping region influences."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import expit

from src.worldgen.field.boundary_vector import (
    BoundaryVectorHessianSample,
    BoundaryVectorJacobianSample,
    BoundaryVectorSample,
)
from src.worldgen.field.differential import ScalarHessianSample, VectorHessianSample
from src.worldgen.field.region_influence import RegionInfluenceSample
from src.worldgen.field.region_overlap import (
    RegionOverlapField,
    RegionOverlapHessianSample,
    RegionOverlapSample,
)
from src.worldgen.geometry.vector import relative_motion_components
from src.worldgen.utilities.smooth import smooth_maximum, smooth_minimum


class BoundaryVectorSource(Protocol):
    overlap: RegionOverlapField

    def sample_from_overlap(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryVectorSample: ...

    def sample_from_overlap_with_jacobian(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryVectorJacobianSample: ...

    def sample_from_overlap_with_hessian(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryVectorHessianSample: ...


@dataclass(frozen=True, slots=True)
class BoundaryMotionConfig:
    """Positive transition scales for smooth opening splits and tangent magnitudes."""

    opening_smoothing_width: float = 0.01
    shear_smoothing: float = 0.01


@dataclass(frozen=True, slots=True)
class BoundaryMotionSample:
    """Sparse region-pair metadata and unweighted smooth motion components."""

    query_indices: np.ndarray
    region_pairs: np.ndarray
    plane_distance: np.ndarray
    influence: np.ndarray
    normals: np.ndarray
    opening: np.ndarray
    convergence: np.ndarray
    divergence: np.ndarray
    shear: np.ndarray


@dataclass(frozen=True, slots=True)
class BoundaryMotionGradientSample:
    sample: BoundaryMotionSample
    plane_distance_gradients: np.ndarray
    influence_gradients: np.ndarray
    opening_gradients: np.ndarray
    convergence_gradients: np.ndarray
    divergence_gradients: np.ndarray
    shear_gradients: np.ndarray
    normal_jacobians: np.ndarray

    def __post_init__(self) -> None:
        for gradient in (
            self.plane_distance_gradients,
            self.influence_gradients,
            self.opening_gradients,
            self.convergence_gradients,
            self.divergence_gradients,
            self.shear_gradients,
            self.normal_jacobians,
        ):
            gradient.setflags(write=False)


@dataclass(frozen=True, slots=True)
class BoundaryMotionHessianSample:
    """Sparse region-pair motion values and analytic Cartesian Hessians."""

    query_indices: np.ndarray
    region_pairs: np.ndarray
    plane_distance: ScalarHessianSample
    influence: ScalarHessianSample
    opening: ScalarHessianSample
    convergence: ScalarHessianSample
    divergence: ScalarHessianSample
    shear: ScalarHessianSample
    normals: VectorHessianSample


@dataclass(frozen=True, slots=True)
class BoundaryMotionField:
    """Resolve region-pair motion against source or transported boundary vectors."""

    vectors: BoundaryVectorSource
    config: BoundaryMotionConfig = BoundaryMotionConfig()

    def sample(self, positions: np.ndarray) -> BoundaryMotionSample:
        query_points = np.asarray(positions, dtype=np.float64)
        overlap_sample = self.vectors.overlap.sample(query_points)
        return self.sample_from_overlap(query_points, overlap_sample)

    def sample_from_overlap(
        self, positions: np.ndarray, overlap: RegionOverlapSample
    ) -> BoundaryMotionSample:
        return self.sample_from_vectors(
            self.vectors.sample_from_overlap(positions, overlap)
        )

    def sample_from_vectors(
        self, vector_sample: BoundaryVectorSample
    ) -> BoundaryMotionSample:
        opening, shear = relative_motion_components(
            vector_sample.vectors[:, 0, :],
            vector_sample.vectors[:, 1, :],
            vector_sample.normals,
            shear_smoothing=self.config.shear_smoothing,
        )
        convergence = -smooth_minimum(
            opening, 0.0, width=self.config.opening_smoothing_width
        )
        divergence = smooth_maximum(
            opening, 0.0, width=self.config.opening_smoothing_width
        )
        for values in (opening, convergence, divergence, shear):
            values.setflags(write=False)
        return BoundaryMotionSample(
            query_indices=vector_sample.query_indices,
            region_pairs=vector_sample.region_pairs,
            plane_distance=vector_sample.plane_distance,
            influence=vector_sample.influence,
            normals=vector_sample.normals,
            opening=opening,
            convergence=convergence,
            divergence=divergence,
            shear=shear,
        )

    def sample_with_gradient(
        self, positions: np.ndarray
    ) -> BoundaryMotionGradientSample:
        points = np.asarray(positions, dtype=np.float64)
        regions, gradients = self.vectors.overlap.regions.sample_with_gradient(points)
        return self.sample_from_regions_with_gradient(points, regions, gradients)

    def sample_from_regions_with_gradient(
        self,
        positions: np.ndarray,
        memberships: RegionInfluenceSample,
        membership_gradients: np.ndarray,
        *,
        overlap_sample: RegionOverlapSample | None = None,
        vector_sample: BoundaryVectorJacobianSample | None = None,
    ) -> BoundaryMotionGradientSample:
        """Reuse regional and transported vector differentials for motion channels."""
        points = np.asarray(positions, dtype=np.float64)
        overlap = (
            self.vectors.overlap.sample_from_regions(memberships)
            if overlap_sample is None
            else overlap_sample
        )
        vectors = (
            self.vectors.sample_from_overlap_with_jacobian(points, overlap)
            if vector_sample is None
            else vector_sample
        )
        sample = self.sample_from_vectors(vectors.sample)
        plane_gradients = overlap.normals
        rows = overlap.query_indices
        a, b = overlap.region_pairs.T
        influence_gradients = 4.0 * (
            membership_gradients[rows, a] * memberships.weights[rows, b, None]
            + memberships.weights[rows, a, None] * membership_gradients[rows, b]
        )
        relative = vectors.sample.vectors[:, 1] - vectors.sample.vectors[:, 0]
        relative_jacobian = vectors.jacobians[:, 1] - vectors.jacobians[:, 0]
        opening_gradients = np.einsum(
            "nij,ni->nj", relative_jacobian, sample.normals
        ) + np.einsum("ni,nij->nj", relative, vectors.normal_jacobians)
        scaled_opening = sample.opening / self.config.opening_smoothing_width
        convergence_gradients = -expit(-scaled_opening)[:, None] * opening_gradients
        divergence_gradients = expit(scaled_opening)[:, None] * opening_gradients
        sliding = relative - sample.opening[:, None] * sample.normals
        sliding_gradient = (
            relative_jacobian
            - np.einsum("ni,nj->nij", sample.normals, opening_gradients)
            - sample.opening[:, None, None] * vectors.normal_jacobians
        )
        squared = np.einsum("ni,ni->n", sliding, sliding)
        shear_gradients = (
            np.einsum("ni,nij->nj", sliding, sliding_gradient)
            / np.sqrt(squared + self.config.shear_smoothing**2)[:, None]
        )
        return BoundaryMotionGradientSample(
            sample=sample,
            plane_distance_gradients=plane_gradients,
            influence_gradients=influence_gradients,
            opening_gradients=opening_gradients,
            convergence_gradients=convergence_gradients,
            divergence_gradients=divergence_gradients,
            shear_gradients=shear_gradients,
            normal_jacobians=vectors.normal_jacobians,
        )

    def sample_with_hessian(self, positions: np.ndarray) -> BoundaryMotionHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        memberships, gradients, hessians = (
            self.vectors.overlap.regions.sample_with_hessian(points)
        )
        return self.sample_from_regions_with_hessian(
            points, memberships, gradients, hessians
        )

    def sample_from_regions_with_hessian(
        self,
        positions: np.ndarray,
        memberships: RegionInfluenceSample,
        membership_gradients: np.ndarray,
        membership_hessians: np.ndarray,
        *,
        overlap_sample: RegionOverlapHessianSample | None = None,
        vector_sample: BoundaryVectorHessianSample | None = None,
    ) -> BoundaryMotionHessianSample:
        """Reuse regional, overlap, and vector Hessians for all motion channels."""
        points = np.asarray(positions, dtype=np.float64)
        overlap = (
            self.vectors.overlap.sample_from_regions_with_hessian(
                memberships, membership_gradients, membership_hessians
            )
            if overlap_sample is None
            else overlap_sample
        )
        overlap_record = overlap.sample
        vectors = (
            self.vectors.sample_from_overlap_with_hessian(points, overlap_record)
            if vector_sample is None
            else vector_sample
        )
        sample = self.sample_from_vectors(vectors.sample)
        count = len(overlap_record.query_indices)
        influence = overlap.influence
        plane_distance = ScalarHessianSample(
            overlap_record.plane_distance,
            overlap_record.normals,
            np.zeros((count, 3, 3), dtype=np.float64),
        )
        relative = vectors.sample.vectors[:, 1] - vectors.sample.vectors[:, 0]
        relative_jacobian = vectors.jacobians[:, 1] - vectors.jacobians[:, 0]
        relative_hessian = vectors.hessians[:, 1] - vectors.hessians[:, 0]
        normal = vectors.sample.normals
        normal_jacobian = vectors.normal_jacobians
        normal_hessian = vectors.normal_hessians
        opening_gradients = np.einsum(
            "nij,ni->nj", relative_jacobian, normal
        ) + np.einsum("ni,nij->nj", relative, normal_jacobian)
        opening_hessians = (
            np.einsum("nijk,ni->njk", relative_hessian, normal)
            + np.einsum("nij,nik->njk", relative_jacobian, normal_jacobian)
            + np.einsum("nik,nij->njk", relative_jacobian, normal_jacobian)
            + np.einsum("ni,nijk->njk", relative, normal_hessian)
        )
        opening = ScalarHessianSample(
            sample.opening, opening_gradients, opening_hessians
        )
        width = self.config.opening_smoothing_width
        probability = expit(sample.opening / width)
        response_second = probability * (1.0 - probability) / width
        divergence = ScalarHessianSample(
            sample.divergence,
            probability[:, None] * opening_gradients,
            probability[:, None, None] * opening_hessians
            + response_second[:, None, None]
            * np.einsum("ni,nj->nij", opening_gradients, opening_gradients),
        )
        convergence_probability = expit(-sample.opening / width)
        convergence_second = (
            convergence_probability * (1.0 - convergence_probability) / width
        )
        convergence = ScalarHessianSample(
            sample.convergence,
            -convergence_probability[:, None] * opening_gradients,
            -convergence_probability[:, None, None] * opening_hessians
            + convergence_second[:, None, None]
            * np.einsum("ni,nj->nij", opening_gradients, opening_gradients),
        )
        sliding = relative - sample.opening[:, None] * normal
        sliding_gradient = (
            relative_jacobian
            - np.einsum("ni,nj->nij", normal, opening_gradients)
            - sample.opening[:, None, None] * normal_jacobian
        )
        sliding_hessian = (
            relative_hessian
            - np.einsum("nai,nj->naij", normal_jacobian, opening_gradients)
            - np.einsum("naj,ni->naij", normal_jacobian, opening_gradients)
            - np.einsum("na,nij->naij", normal, opening_hessians)
            - sample.opening[:, None, None, None] * normal_hessian
        )
        squared = np.einsum("ni,ni->n", sliding, sliding)
        squared_gradients = 2.0 * np.einsum("ni,nij->nj", sliding, sliding_gradient)
        squared_hessians = 2.0 * np.einsum(
            "ni,nijk->njk", sliding, sliding_hessian
        ) + 2.0 * np.einsum("nij,nik->njk", sliding_gradient, sliding_gradient)
        smoothing = self.config.shear_smoothing
        root = np.sqrt(squared + smoothing * smoothing)
        first = 1.0 / (2.0 * root)
        second = -1.0 / (4.0 * root**3)
        shear_gradients = first[:, None] * squared_gradients
        shear_hessians = first[:, None, None] * squared_hessians + second[
            :, None, None
        ] * np.einsum("ni,nj->nij", squared_gradients, squared_gradients)
        shear = ScalarHessianSample(sample.shear, shear_gradients, shear_hessians)
        return BoundaryMotionHessianSample(
            query_indices=overlap_record.query_indices,
            region_pairs=overlap_record.region_pairs,
            plane_distance=plane_distance,
            influence=influence,
            opening=opening,
            convergence=convergence,
            divergence=divergence,
            shear=shear,
            normals=VectorHessianSample(normal, normal_jacobian, normal_hessian),
        )
