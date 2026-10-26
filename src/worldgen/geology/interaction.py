"""Continuous geological context for overlapping source-space region pairs."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.boundary_motion import (
    BoundaryMotionHessianSample,
)
from src.worldgen.field.differential import ScalarHessianSample
from src.worldgen.field.protocols import ScalarField, VectorField
from src.worldgen.geology.material import (
    MaterialBlendConfig,
    CrustInfluenceSample,
    continental_response_weight,
    continental_response_derivative,
    continental_response_second_derivative,
)
from src.worldgen.geology.subduction_preference import (
    PolarityConfig,
    overriding_weights,
    overriding_weight_derivative,
    overriding_weight_second_derivative,
)


@dataclass(frozen=True, slots=True)
class TectonicContextSample:
    """Motion and material interpretation for active ordered region pairs."""

    plane_distance: np.ndarray
    continental_blend: np.ndarray
    b_overrides_weight: np.ndarray
    convergence: np.ndarray
    divergence: np.ndarray
    shear: np.ndarray
    influence: np.ndarray


@dataclass(frozen=True, slots=True)
class TectonicContextGradientSample:
    sample: TectonicContextSample
    plane_distance_gradients: np.ndarray
    continental_blend_gradients: np.ndarray
    b_overrides_weight_gradients: np.ndarray
    convergence_gradients: np.ndarray
    divergence_gradients: np.ndarray
    shear_gradients: np.ndarray
    influence_gradients: np.ndarray

    def __post_init__(self) -> None:
        for gradient in (
            self.plane_distance_gradients,
            self.continental_blend_gradients,
            self.b_overrides_weight_gradients,
            self.convergence_gradients,
            self.divergence_gradients,
            self.shear_gradients,
            self.influence_gradients,
        ):
            gradient.setflags(write=False)


@dataclass(frozen=True, slots=True)
class TectonicContextHessianSample:
    plane_distance: ScalarHessianSample
    continental_blend: ScalarHessianSample
    b_overrides_weight: ScalarHessianSample
    convergence: ScalarHessianSample
    divergence: ScalarHessianSample
    shear: ScalarHessianSample
    influence: ScalarHessianSample


@dataclass(frozen=True, slots=True)
class TectonicContextField:
    """Combine pair motion with injected crust and subduction-preference fields."""

    continental_weight: ScalarField
    preference: VectorField
    pair_signs: np.ndarray
    directed: bool
    blend: MaterialBlendConfig = MaterialBlendConfig()
    polarity: PolarityConfig = PolarityConfig()

    def __post_init__(self) -> None:
        pair_signs = np.array(self.pair_signs, dtype=np.float64, copy=True)
        pair_signs.setflags(write=False)
        object.__setattr__(self, "pair_signs", pair_signs)

    def _interpret_pairs(self, positions, motion, material_sample, preference_vectors):
        indices = motion.query_indices
        if len(indices) == 0:
            empty = np.empty(0, dtype=np.float64)
            empty.setflags(write=False)
            return empty, empty
        material = (
            self.continental_weight.sample(positions)
            if material_sample is None
            else material_sample.continental_weight
        )
        region_a, region_b = motion.region_pairs.T
        blend = continental_response_weight(material[indices], self.blend)
        if self.directed:
            vectors = (
                self.preference.sample(positions)
                if preference_vectors is None
                else preference_vectors
            )
            dot = np.einsum("ij,ij->i", vectors[indices], motion.normals)
        else:
            dot = np.zeros(len(indices), dtype=np.float64)
        override = overriding_weights(
            dot,
            self.pair_signs[region_a, region_b],
            directed=self.directed,
            config=self.polarity,
        )
        blend.setflags(write=False)
        return blend, override

    def sample_pairs(
        self, positions, motion, *, material_sample=None, preference_vectors=None
    ):
        points = np.asarray(positions, dtype=np.float64)
        if len(motion.query_indices) == 0:
            empty = np.empty(0, dtype=np.float64)
            empty.setflags(write=False)
            return TectonicContextSample(
                empty, empty, empty, empty, empty, empty, empty
            )
        blend, override = self._interpret_pairs(
            points, motion, material_sample, preference_vectors
        )
        return TectonicContextSample(
            motion.plane_distance,
            blend,
            override,
            motion.convergence,
            motion.divergence,
            motion.shear,
            motion.influence,
        )

    def overriding_weights(
        self, positions, motion, *, material_sample=None, preference_vectors=None
    ):
        return self._interpret_pairs(
            np.asarray(positions, dtype=np.float64),
            motion,
            material_sample,
            preference_vectors,
        )[1]

    def sample_pairs_with_gradient(
        self,
        positions,
        motion,
        *,
        material_sample=None,
        material_gradient=None,
        preference_vectors=None,
        preference_jacobian=None,
    ):
        points = np.asarray(positions, dtype=np.float64)
        pair = motion.sample
        indices = pair.query_indices
        if material_sample is None:
            material_result = self.continental_weight.sample_with_gradient(points)
            material = material_result.values
            material_gradient = material_result.gradients
        else:
            material = material_sample.continental_weight
        if self.directed and preference_vectors is None:
            pref = self.preference.sample_with_jacobian(points)
            preference_vectors, preference_jacobian = pref.values, pref.jacobians
        a, b = (
            pair.region_pairs.T
            if len(indices)
            else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        blend = continental_response_weight(material[indices], self.blend)
        blend_gradient = (
            continental_response_derivative(material[indices], self.blend)[:, None]
            * material_gradient[indices]
        )
        if self.directed:
            dot = np.einsum("ni,ni->n", preference_vectors[indices], pair.normals)
            dot_gradient = np.einsum(
                "ni,nij->nj", pair.normals, preference_jacobian[indices]
            ) + np.einsum(
                "ni,nij->nj", preference_vectors[indices], motion.normal_jacobians
            )
            override_gradient = (
                overriding_weight_derivative(
                    dot, self.pair_signs[a, b], directed=True, config=self.polarity
                )[:, None]
                * dot_gradient
            )
        else:
            override_gradient = np.zeros((len(indices), 3), dtype=np.float64)
        sample = TectonicContextSample(
            pair.plane_distance,
            blend,
            overriding_weights(
                np.einsum("ni,ni->n", preference_vectors[indices], pair.normals),
                self.pair_signs[a, b],
                directed=True,
                config=self.polarity,
            )
            if self.directed
            else overriding_weights(
                np.zeros(len(indices)),
                self.pair_signs[a, b],
                directed=False,
                config=self.polarity,
            ),
            pair.convergence,
            pair.divergence,
            pair.shear,
            pair.influence,
        )
        return TectonicContextGradientSample(
            sample,
            motion.plane_distance_gradients,
            blend_gradient,
            override_gradient,
            motion.convergence_gradients,
            motion.divergence_gradients,
            motion.shear_gradients,
            motion.influence_gradients,
        )

    def sample_pairs_with_hessian(
        self,
        positions: np.ndarray,
        motion: BoundaryMotionHessianSample,
        *,
        material_sample: CrustInfluenceSample | None = None,
        material_gradient: np.ndarray | None = None,
        material_hessian: np.ndarray | None = None,
        preference_vectors: np.ndarray | None = None,
        preference_jacobian: np.ndarray | None = None,
        preference_hessian: np.ndarray | None = None,
    ) -> TectonicContextHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        indices = motion.query_indices
        if len(indices) == 0:
            empty_values = np.empty(0, dtype=np.float64)
            empty_gradients = np.empty((0, 3), dtype=np.float64)
            empty_hessians = np.empty((0, 3, 3), dtype=np.float64)
            empty = ScalarHessianSample(empty_values, empty_gradients, empty_hessians)
            return TectonicContextHessianSample(
                motion.plane_distance,
                empty,
                empty,
                motion.convergence,
                motion.divergence,
                motion.shear,
                motion.influence,
            )
        if material_sample is None:
            material_result = self.continental_weight.sample_with_hessian(points)
            material, material_gradient, material_hessian = (
                material_result.values,
                material_result.gradients,
                material_result.hessians,
            )
        else:
            material = material_sample.continental_weight
        if self.directed and preference_vectors is None:
            pref = self.preference.sample_with_hessian(points)
            preference_vectors, preference_jacobian, preference_hessian = (
                pref.values,
                pref.jacobians,
                pref.hessians,
            )
        a, b = (
            motion.region_pairs.T
            if len(indices)
            else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        vals = material[indices]
        first = continental_response_derivative(vals, self.blend)
        second = continental_response_second_derivative(vals, self.blend)
        blend_values = continental_response_weight(vals, self.blend)
        blend_gradients = first[:, None] * material_gradient[indices]
        blend_hessians = first[:, None, None] * material_hessian[indices]
        blend_hessians += second[:, None, None] * np.einsum(
            "ni,nj->nij", material_gradient[indices], material_gradient[indices]
        )
        if self.directed:
            normal = motion.normals.values
            normal_jacobian = motion.normals.jacobians
            vector = preference_vectors[indices]
            jac = preference_jacobian[indices]
            dot = np.einsum("ni,ni->n", vector, normal)
            dot_g = np.einsum("ni,nij->nj", normal, jac) + np.einsum(
                "ni,nij->nj", vector, normal_jacobian
            )
            dot_h = np.einsum(
                "na,naij->nij", normal, preference_hessian[indices]
            ) + np.einsum("na,naij->nij", vector, motion.normals.hessians)
            dot_h += np.einsum("nai,naj->nij", jac, normal_jacobian) + np.einsum(
                "naj,nai->nij", jac, normal_jacobian
            )
            polarity_first = overriding_weight_derivative(
                dot, self.pair_signs[a, b], directed=True, config=self.polarity
            )
            polarity_second = overriding_weight_second_derivative(
                dot, self.pair_signs[a, b], directed=True, config=self.polarity
            )
            override = overriding_weights(
                dot, self.pair_signs[a, b], directed=True, config=self.polarity
            )
            override_g = polarity_first[:, None] * dot_g
            override_h = polarity_first[:, None, None] * dot_h
            override_h += polarity_second[:, None, None] * np.einsum(
                "ni,nj->nij", dot_g, dot_g
            )
        else:
            size = len(indices)
            override = overriding_weights(
                np.zeros(size),
                self.pair_signs[a, b],
                directed=False,
                config=self.polarity,
            )
            override_g = np.zeros((size, 3), dtype=np.float64)
            override_h = np.zeros((size, 3, 3), dtype=np.float64)
        return TectonicContextHessianSample(
            motion.plane_distance,
            ScalarHessianSample(blend_values, blend_gradients, blend_hessians),
            ScalarHessianSample(override, override_g, override_h),
            motion.convergence,
            motion.divergence,
            motion.shear,
            motion.influence,
        )
