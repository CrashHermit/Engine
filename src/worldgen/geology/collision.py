"""Collision relief profiles and their compiled per-pair evaluators."""

from dataclasses import dataclass, field
import numpy as np
from numba import njit, prange
from numba.extending import register_jitable


from src.worldgen.geology.profile_config import ReliefProfileConfig


from src.worldgen.field.differential import (
    ScalarHessianSample,
    compose_scalar_hessian_sample,
    multiply_scalar_hessian_samples,
    scale_scalar_hessian_sample,
    sum_scalar_hessian_samples,
)
from src.worldgen.utilities.curves import (
    saturating_response,
    saturating_response_derivative,
    saturating_response_second_derivative,
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
    smoothstep_derivative_scalar,
    smoothstep_scalar,
)


@dataclass(frozen=True, slots=True)
class CollisionConfig:
    profile: ReliefProfileConfig = field(
        default_factory=lambda: ReliefProfileConfig(
            width_percent=18.0, height_percent=0.03534
        )
    )
    crest_width_fraction: float = 0.2


@register_jitable
def collision_profile_with_partials(
    distance: float, width: float, crest_width_fraction: float
) -> tuple[float, float, float, float]:
    """Return broad/crest profiles and their distance derivatives."""
    if width <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    broad = smoothstep_scalar(1.0 - distance / width)
    crest_input = distance / (width * crest_width_fraction)
    crest_complement = 1.0 - smoothstep_scalar(crest_input)
    crest = crest_complement * crest_complement
    broad_derivative = -smoothstep_derivative_scalar(1.0 - distance / width) / width
    crest_derivative = (
        -2.0
        * crest_complement
        * smoothstep_derivative_scalar(crest_input)
        / (width * crest_width_fraction)
    )
    return broad, crest, broad_derivative, crest_derivative


@register_jitable
def collision_profile(
    distance: float, width: float, crest_width_fraction: float
) -> tuple[float, float]:
    """Return normalized broad mountain response and squared crest weight."""
    broad = smoothstep_scalar(1.0 - distance / width)
    crest_weight = 1.0 - smoothstep_scalar(distance / (width * crest_width_fraction))
    return broad, crest_weight**2


@register_jitable
def collision_value(distance, parameters, peak):
    """Evaluate broad uplift and a narrow crest without temporary arrays."""
    width, height, crest_width, crest_height = parameters
    if distance >= width:
        return 0.0
    broad, crest = collision_profile(distance, width, crest_width)
    return peak * (broad + crest_height * crest) * height


@njit(cache=True)
def collision_relief(
    distances: np.ndarray,
    convergence: np.ndarray,
    width: float,
    height: float,
    crest_width_fraction: float = 0.3,
    crest_height_multiplier: float = 2.0,
) -> np.ndarray:
    """Broad collision uplift with an independently weighted narrow crest."""
    result = np.empty(len(distances), dtype=np.float64)
    parameters = (width, height, crest_width_fraction, crest_height_multiplier)
    for i in range(len(distances)):
        result[i] = collision_value(distances[i], parameters, convergence[i])
    return result


def collision_response(
    plane_distance: np.ndarray,
    convergence: np.ndarray,
    *,
    parameters: tuple[float, float, float],
    response_scale: float,
    ridge_weights: np.ndarray | None = None,
    ridge_blend: float = 0.0,
) -> np.ndarray:
    """Return unweighted collision relief including motion and crest detail."""
    width, height, crest_width = parameters
    motion = saturating_response(convergence, scale=response_scale)
    distance = np.abs(plane_distance)
    values = collision_relief(
        distance, motion, width, height, crest_width_fraction=crest_width
    )
    if ridge_weights is not None and ridge_blend != 0.0:
        broad = collision_relief(
            distance, motion, width, height, crest_height_multiplier=0.0
        )
        values = (1.0 - ridge_blend) * values + ridge_blend * broad * (
            1.0 + 2.0 * ridge_weights
        )
    return values


@register_jitable(inline="always")
def _collision_response_with_gradient(
    plane_distance: np.ndarray,
    convergence_values: np.ndarray,
    plane_distance_gradients: np.ndarray,
    convergence_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    parameters: tuple[float, float, float],
    response_scale: float,
    ridge_blend: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the collision response before material and overlap blending."""
    width, height, crest_width = parameters
    count = len(plane_distance)
    values = np.empty(count, dtype=np.float64)
    gradients = np.empty((count, 3), dtype=np.float64)
    for i in prange(count):
        broad, crest, broad_d, crest_d = collision_profile_with_partials(
            abs(plane_distance[i]), width, crest_width
        )
        base_shape = broad + 2.0 * crest
        shape_d = broad_d + 2.0 * crest_d
        if len(detail_weights) != 0 and ridge_blend != 0.0:
            shape_d = (1.0 - ridge_blend) * shape_d + ridge_blend * broad_d * (
                1.0 + 2.0 * detail_weights[i]
            )
        convergence = saturating_response(convergence_values[i], scale=response_scale)
        chain = saturating_response_derivative(
            convergence_values[i], scale=response_scale
        )
        shape = base_shape
        if len(detail_weights) != 0 and ridge_blend != 0.0:
            shape = (1.0 - ridge_blend) * shape + ridge_blend * broad * (
                1.0 + 2.0 * detail_weights[i]
            )
        values[i] = convergence * base_shape * height
        if len(detail_weights) != 0 and ridge_blend != 0.0:
            values[i] = (1.0 - ridge_blend) * values[i] + ridge_blend * (
                convergence * broad * height
            ) * (1.0 + 2.0 * detail_weights[i])
        for axis in range(3):
            shape_gradient = shape_d * (
                np.sign(plane_distance[i]) * plane_distance_gradients[i, axis]
            )
            if len(detail_weights) != 0 and ridge_blend != 0.0:
                shape_gradient += (
                    ridge_blend * broad * 2.0 * detail_weight_gradients[i, axis]
                )
            gradients[i, axis] = height * (
                convergence_gradients[i, axis] * chain * shape
                + convergence * shape_gradient
            )
    return values, gradients


_collision_response_serial = njit(cache=True)(_collision_response_with_gradient)


@njit(cache=True, parallel=True)
def _collision_response_parallel(
    plane_distance: np.ndarray,
    convergence_values: np.ndarray,
    plane_distance_gradients: np.ndarray,
    convergence_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    parameters: tuple[float, float, float],
    response_scale: float,
    ridge_blend: float,
) -> tuple[np.ndarray, np.ndarray]:
    return _collision_response_with_gradient(
        plane_distance,
        convergence_values,
        plane_distance_gradients,
        convergence_gradients,
        detail_weights,
        detail_weight_gradients,
        parameters,
        response_scale,
        ridge_blend,
    )


def collision_response_with_gradient(
    plane_distance: np.ndarray,
    convergence_values: np.ndarray,
    plane_distance_gradients: np.ndarray,
    convergence_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    parameters: tuple[float, float, float],
    response_scale: float,
    ridge_blend: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate motion-modulated collision relief and its Cartesian gradient.

    Parameters are width, height, and crest-width fraction. Empty detail
    weights disable ridge detail. Material mixing and overlap are not applied.
    """
    kernel = _collision_response_serial
    if len(plane_distance) >= 1024:
        kernel = _collision_response_parallel
    return kernel(
        plane_distance,
        convergence_values,
        plane_distance_gradients,
        convergence_gradients,
        detail_weights,
        detail_weight_gradients,
        parameters,
        response_scale,
        ridge_blend,
    )


def collision_profile_with_hessian(
    plane_distance: ScalarHessianSample,
    width: float,
    crest_width_fraction: float,
) -> tuple[ScalarHessianSample, ScalarHessianSample]:
    """Return broad and squared-crest profiles through Cartesian Hessians."""
    if width <= 0.0:
        count = len(plane_distance.values)
        zeros = np.zeros(count, dtype=np.float64)
        gradients = np.zeros((count, 3), dtype=np.float64)
        hessians = np.zeros((count, 3, 3), dtype=np.float64)
        empty = ScalarHessianSample(zeros, gradients, hessians)
        return empty, ScalarHessianSample(
            zeros.copy(), gradients.copy(), hessians.copy()
        )
    distance = plane_distance.values
    magnitude = np.abs(distance)
    direction = np.sign(distance)

    broad_input = 1.0 - magnitude / width
    broad_values = smoothstep(broad_input)
    broad_first = -smoothstep_derivative(broad_input) / width * direction
    broad_second = smoothstep_second_derivative(broad_input) / (width * width)

    crest_input = magnitude / (width * crest_width_fraction)
    crest_complement = 1.0 - smoothstep(crest_input)
    crest_complement_first = (
        -smoothstep_derivative(crest_input) / (width * crest_width_fraction) * direction
    )
    crest_complement_second = -smoothstep_second_derivative(crest_input) / (
        width * width * crest_width_fraction * crest_width_fraction
    )
    crest_values = crest_complement * crest_complement
    crest_first = 2.0 * crest_complement * crest_complement_first
    crest_second = (
        2.0 * crest_complement_first * crest_complement_first
        + 2.0 * crest_complement * crest_complement_second
    )
    return (
        compose_scalar_hessian_sample(
            plane_distance, broad_values, broad_first, broad_second
        ),
        compose_scalar_hessian_sample(
            plane_distance, crest_values, crest_first, crest_second
        ),
    )


def collision_response_with_hessian(
    plane_distance: ScalarHessianSample,
    convergence: ScalarHessianSample,
    *,
    parameters: tuple[float, float, float],
    response_scale: float,
    ridge_weights: ScalarHessianSample | None = None,
    ridge_blend: float = 0.0,
) -> ScalarHessianSample:
    """Compose unweighted collision relief, motion, and optional ridge detail."""
    width, height, crest_width = parameters
    broad, crest = collision_profile_with_hessian(plane_distance, width, crest_width)
    base_shape = sum_scalar_hessian_samples(
        (broad, scale_scalar_hessian_sample(crest, 2.0)), len(plane_distance.values)
    )
    shape = base_shape
    if ridge_weights is not None and ridge_blend != 0.0:
        detail_factor = scale_scalar_hessian_sample(ridge_weights, 2.0)
        detail_factor = ScalarHessianSample(
            1.0 + detail_factor.values,
            detail_factor.gradients,
            detail_factor.hessians,
        )
        detailed_shape = multiply_scalar_hessian_samples(broad, detail_factor)
        shape = sum_scalar_hessian_samples(
            (
                scale_scalar_hessian_sample(base_shape, 1.0 - ridge_blend),
                scale_scalar_hessian_sample(detailed_shape, ridge_blend),
            ),
            len(plane_distance.values),
        )
    saturation = np.hypot(convergence.values, response_scale)
    motion_values = convergence.values / saturation
    motion_first = response_scale**2 / saturation**3
    motion_second = saturating_response_second_derivative(
        convergence.values, response_scale
    )
    motion = compose_scalar_hessian_sample(
        convergence, motion_values, motion_first, motion_second
    )
    return scale_scalar_hessian_sample(
        multiply_scalar_hessian_samples(motion, shape), height
    )
