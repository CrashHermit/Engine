"""Divergent ridge, rift, and flank profiles with compiled evaluators."""

from dataclasses import dataclass, field
import numpy as np
from numba import njit, prange
from numba.extending import register_jitable


from src.worldgen.geology.profile_config import ReliefProfileConfig


from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    multiply_scalar_samples,
    sum_scalar_samples,
    compose_scalar_hessian_sample,
    multiply_scalar_hessian_samples,
    scale_scalar_hessian_sample,
    sum_scalar_hessian_samples,
)
from src.worldgen.geology.interaction import (
    TectonicContextGradientSample,
    TectonicContextHessianSample,
    TectonicContextSample,
)
from src.worldgen.geology.ridge_detail import RidgeDetailConfig, _gradient_detail_arrays
from src.worldgen.utilities.curves import (
    clamp_unit,
    saturating_response,
    saturating_response_derivative,
    saturating_response_second_derivative,
    smoothstep,
    smoothstep_derivative,
    smoothstep_derivative_scalar,
    smoothstep_scalar,
    smoothstep_second_derivative,
    smoothstep_second_derivative_scalar,
)


@dataclass(frozen=True, slots=True)
class DivergenceConfig:
    rift: ReliefProfileConfig = field(
        default_factory=lambda: ReliefProfileConfig(
            width_percent=12.0, height_percent=0.0314
        )
    )
    ridge: ReliefProfileConfig = field(
        default_factory=lambda: ReliefProfileConfig(
            width_percent=24.0, height_percent=0.03534
        )
    )
    ridge_axial_width_fraction: float = 0.125


_PARALLEL_GRADIENT_RECORDS = 1024


@register_jitable
def divergent_response(continental: bool) -> float:
    """Return the sign of divergent axial relief for a crust type."""
    return -1.0 if continental else 1.0


@register_jitable
def divergent_profile(
    distance: float,
    width: float,
    continental: bool,
    axial_width_fraction: float = 0.25,
    axial_depth_multiplier: float = 0.65,
    shoulder_height_multiplier: float = 0.35,
) -> float:
    """Return normalized divergent relief at distance from its boundary."""
    if width <= 0.0:
        return 0.0
    t = clamp_unit(distance / width)
    broad_input = 1.0 - t
    axial_input = 1.0 - t / axial_width_fraction
    broad = smoothstep_scalar(broad_input)
    axial = smoothstep_scalar(axial_input)
    signed_axial = divergent_response(continental) * axial_depth_multiplier * axial
    if continental:
        shoulders = (
            shoulder_height_multiplier * 16.0 * t * t * (1.0 - t) * (1.0 - t) * broad
        )
        return shoulders + signed_axial
    return broad - signed_axial


@register_jitable
def divergent_profile_with_partials(
    distance: float,
    width: float,
    continental: bool,
    axial_width_fraction: float = 0.25,
    axial_depth_multiplier: float = 0.65,
    shoulder_height_multiplier: float = 0.35,
) -> tuple[float, float]:
    """Return divergent relief and its distance derivative."""
    if width <= 0.0 or distance >= width:
        return 0.0, 0.0
    t = clamp_unit(distance / width)
    broad_input = 1.0 - t
    axial_input = 1.0 - t / axial_width_fraction
    broad = smoothstep_scalar(broad_input)
    broad_dt = -smoothstep_derivative_scalar(broad_input)
    axial_dt = -smoothstep_derivative_scalar(axial_input) / axial_width_fraction
    signed_axial_dt = (
        divergent_response(continental) * axial_depth_multiplier * axial_dt
    )
    if continental:
        shoulder_base = 16.0 * t * t * (1.0 - t) * (1.0 - t)
        shoulder_dt = 32.0 * t * (1.0 - t) * (1.0 - 2.0 * t)
        derivative_t = (
            shoulder_height_multiplier
            * (shoulder_dt * broad + shoulder_base * broad_dt)
            + signed_axial_dt
        )
    else:
        derivative_t = broad_dt - signed_axial_dt
    value = divergent_profile(
        distance,
        width,
        continental,
        axial_width_fraction,
        axial_depth_multiplier,
        shoulder_height_multiplier,
    )
    return value, derivative_t / width


def _profile_derivatives(
    distance: float,
    width: float,
    continental: bool,
    axial_width_fraction: float,
    axial_depth_multiplier: float,
    shoulder_height_multiplier: float,
) -> tuple[float, float, float]:
    """Return profile value and first two derivatives by nonnegative distance."""
    if width <= 0.0 or distance >= width:
        return 0.0, 0.0, 0.0
    t = distance / width
    broad_input = 1.0 - t
    axial_input = 1.0 - t / axial_width_fraction
    broad = smoothstep_scalar(broad_input)
    broad_t = -smoothstep_derivative_scalar(broad_input)
    broad_tt = smoothstep_second_derivative_scalar(broad_input)
    axial = smoothstep_scalar(axial_input)
    axial_t = -smoothstep_derivative_scalar(axial_input) / axial_width_fraction
    axial_tt = smoothstep_second_derivative_scalar(axial_input) / (
        axial_width_fraction * axial_width_fraction
    )
    sign = -1.0 if continental else 1.0
    if continental:
        shoulder = 16.0 * t * t * (1.0 - t) * (1.0 - t)
        shoulder_t = 32.0 * t * (1.0 - t) * (1.0 - 2.0 * t)
        shoulder_tt = 32.0 - 192.0 * t + 192.0 * t * t
        value = (
            shoulder_height_multiplier * shoulder * broad
            + sign * axial_depth_multiplier * axial
        )
        first_t = (
            shoulder_height_multiplier * (shoulder_t * broad + shoulder * broad_t)
            + sign * axial_depth_multiplier * axial_t
        )
        second_t = (
            shoulder_height_multiplier
            * (shoulder_tt * broad + 2.0 * shoulder_t * broad_t + shoulder * broad_tt)
            + sign * axial_depth_multiplier * axial_tt
        )
    else:
        value = broad - sign * axial_depth_multiplier * axial
        first_t = broad_t - sign * axial_depth_multiplier * axial_t
        second_t = broad_tt - sign * axial_depth_multiplier * axial_tt
    return value, first_t / width, second_t / (width * width)


def divergent_profile_with_hessian(
    plane_distance: ScalarHessianSample,
    width: float,
    continental: bool,
    axial_width_fraction: float = 0.25,
    axial_depth_multiplier: float = 0.65,
    shoulder_height_multiplier: float = 0.35,
) -> ScalarHessianSample:
    """Sample the material-specific compact profile through Hessian order."""
    count = len(plane_distance.values)
    values = np.empty(count, dtype=np.float64)
    first = np.empty(count, dtype=np.float64)
    second = np.empty(count, dtype=np.float64)
    for index, signed_distance in enumerate(plane_distance.values):
        value, first_distance, second_distance = _profile_derivatives(
            abs(signed_distance),
            width,
            continental,
            axial_width_fraction,
            axial_depth_multiplier,
            shoulder_height_multiplier,
        )
        values[index] = value
        first[index] = np.sign(signed_distance) * first_distance
        second[index] = second_distance
    return ScalarHessianSample(
        values,
        first[:, None] * plane_distance.gradients,
        first[:, None, None] * plane_distance.hessians
        + second[:, None, None]
        * plane_distance.gradients[:, :, None]
        * plane_distance.gradients[:, None, :],
    )


@register_jitable
def divergence_value(distance, parameters, peak, continental):
    """Evaluate the existing material-specific divergent response."""
    width, height, axial_width, axial_depth, shoulder_height = parameters
    if distance >= width:
        return 0.0
    profile = divergent_profile(
        distance, width, continental, axial_width, axial_depth, shoulder_height
    )
    return profile * peak * height


@njit(cache=True)
def continental_rift_relief(
    distances: np.ndarray,
    divergence: np.ndarray,
    width: float,
    height: float,
    axial_width_fraction: float = 0.25,
    axial_depth_multiplier: float = 0.65,
    shoulder_height_multiplier: float = 0.35,
) -> np.ndarray:
    """Negative axial rift with positive flanking shoulders."""
    result = np.empty(len(distances), dtype=np.float64)
    parameters = (
        width,
        height,
        axial_width_fraction,
        axial_depth_multiplier,
        shoulder_height_multiplier,
    )
    for i in range(len(distances)):
        result[i] = divergence_value(distances[i], parameters, divergence[i], True)
    return result


@njit(cache=True)
def oceanic_ridge_relief(
    distances: np.ndarray,
    divergence: np.ndarray,
    width: float,
    height: float,
    axial_width_fraction: float = 0.25,
    axial_depth_multiplier: float = 0.65,
) -> np.ndarray:
    """Broad positive ridge with a central axial depression, not a trench."""
    result = np.empty(len(distances), dtype=np.float64)
    parameters = (width, height, axial_width_fraction, axial_depth_multiplier, 0.0)
    for i in range(len(distances)):
        result[i] = divergence_value(distances[i], parameters, divergence[i], False)
    return result


def ridge_flank_weight(distance: np.ndarray, axial_width: float) -> np.ndarray:
    """Return the smooth outer-flank weight beyond the axial feature."""
    return smoothstep((distance - axial_width) / axial_width)


@register_jitable
def ridge_flank_weight_with_partials(
    distance: float, axial_width: float
) -> tuple[float, float]:
    """Return the outer-flank weight and its distance derivative."""
    outer_position = (distance - axial_width) / axial_width
    return (
        smoothstep_scalar(outer_position),
        smoothstep_derivative_scalar(outer_position) / axial_width,
    )


def ridge_flank_weight_with_hessian(
    distance: ScalarHessianSample, axial_width: float
) -> ScalarHessianSample:
    """Return the smooth outer-flank weight through Hessian order."""
    position = (distance.values - axial_width) / axial_width
    first = smoothstep_derivative(position) / axial_width
    second = smoothstep_second_derivative(position) / (axial_width * axial_width)
    return ScalarHessianSample(
        smoothstep(position),
        first[:, None] * distance.gradients,
        first[:, None, None] * distance.hessians
        + second[:, None, None]
        * distance.gradients[:, :, None]
        * distance.gradients[:, None, :],
    )


def _absolute_distance_sample(sample: ScalarHessianSample) -> ScalarHessianSample:
    signs = np.sign(sample.values)
    return ScalarHessianSample(
        np.abs(sample.values),
        signs[:, None] * sample.gradients,
        signs[:, None, None] * sample.hessians,
    )


def divergent_responses_with_hessian(
    plane_distance: ScalarHessianSample,
    divergence: ScalarHessianSample,
    *,
    rift_parameters: tuple[float, float],
    ridge_parameters: tuple[float, float, float],
    response_scale: float,
    detail_weights: ScalarHessianSample | None = None,
    rift_strength: float = 0.0,
    ridge_strength: float = 0.0,
) -> tuple[ScalarHessianSample, ScalarHessianSample]:
    """Return unweighted rift and ridge responses through Hessian order."""
    distance = plane_distance
    rift_width, rift_height = rift_parameters
    ridge_width, ridge_height, ridge_axial = ridge_parameters
    rift = divergent_profile_with_hessian(distance, rift_width, True)
    if detail_weights is None:
        rift_shape = rift
    else:
        shoulders = divergent_profile_with_hessian(
            distance, rift_width, True, axial_depth_multiplier=0.0
        )
        signed_detail = compose_scalar_hessian_sample(
            detail_weights,
            2.0 * detail_weights.values - 1.0,
            np.full(len(detail_weights.values), 2.0),
            np.zeros(len(detail_weights.values)),
        )
        rift_shape = sum_scalar_hessian_samples(
            (
                rift,
                scale_scalar_hessian_sample(
                    multiply_scalar_hessian_samples(shoulders, signed_detail),
                    rift_strength,
                ),
            ),
            len(rift.values),
        )
    ridge = divergent_profile_with_hessian(
        distance, ridge_width, False, axial_width_fraction=ridge_axial
    )
    if detail_weights is None:
        ridge_shape = ridge
    else:
        outer = ridge_flank_weight_with_hessian(
            _absolute_distance_sample(distance), ridge_width * ridge_axial
        )
        signed_detail = compose_scalar_hessian_sample(
            detail_weights,
            2.0 * detail_weights.values - 1.0,
            np.full(len(detail_weights.values), 2.0),
            np.zeros(len(detail_weights.values)),
        )
        unit = ScalarHessianSample(
            np.ones(len(outer.values)),
            np.zeros_like(outer.gradients),
            np.zeros_like(outer.hessians),
        )
        factor = sum_scalar_hessian_samples(
            (
                unit,
                scale_scalar_hessian_sample(
                    multiply_scalar_hessian_samples(outer, signed_detail),
                    ridge_strength,
                ),
            ),
            len(outer.values),
        )
        ridge_shape = multiply_scalar_hessian_samples(ridge, factor)
    motion = compose_scalar_hessian_sample(
        divergence,
        saturating_response(divergence.values, response_scale),
        saturating_response_derivative(divergence.values, response_scale),
        saturating_response_second_derivative(divergence.values, response_scale),
    )
    return (
        scale_scalar_hessian_sample(
            multiply_scalar_hessian_samples(rift_shape, motion), rift_height
        ),
        scale_scalar_hessian_sample(
            multiply_scalar_hessian_samples(ridge_shape, motion), ridge_height
        ),
    )


@register_jitable(inline="always")
def _divergent_responses_with_gradient(
    plane_distance: np.ndarray,
    divergence_values: np.ndarray,
    plane_distance_gradients: np.ndarray,
    divergence_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    rift_parameters: tuple[float, float],
    ridge_parameters: tuple[float, float, float],
    response_scale: float,
    rift_strength: float,
    ridge_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rift_width, rift_height = rift_parameters
    ridge_width, ridge_height, ridge_axial = ridge_parameters
    count = len(plane_distance)
    rift_values = np.empty(count, dtype=np.float64)
    rift_gradients = np.empty((count, 3), dtype=np.float64)
    ridge_values = np.empty(count, dtype=np.float64)
    ridge_gradients = np.empty((count, 3), dtype=np.float64)
    for i in prange(count):
        distance = abs(plane_distance[i])
        distance_sign = np.sign(plane_distance[i])
        rift, rift_d = divergent_profile_with_partials(distance, rift_width, True)
        shoulders, shoulders_d = divergent_profile_with_partials(
            distance, rift_width, True, axial_depth_multiplier=0.0
        )
        signed_detail = (
            0.0 if len(detail_weights) == 0 else 2.0 * detail_weights[i] - 1.0
        )
        rift_shape = rift + rift_strength * shoulders * signed_detail
        rift_shape_d = rift_d + rift_strength * shoulders_d * signed_detail
        divergence = saturating_response(divergence_values[i], scale=response_scale)
        divergence_chain = saturating_response_derivative(
            divergence_values[i], scale=response_scale
        )
        ridge, ridge_d = divergent_profile_with_partials(
            distance, ridge_width, False, axial_width_fraction=ridge_axial
        )
        outer, outer_d = ridge_flank_weight_with_partials(
            distance, ridge_width * ridge_axial
        )
        ridge_scale = 1.0 + ridge_strength * outer * signed_detail
        ridge_shape = ridge * ridge_scale
        rift_base = rift * divergence * rift_height
        shoulders_base = shoulders * divergence * rift_height
        ridge_base = ridge * divergence * ridge_height
        rift_values[i] = rift_base + rift_strength * shoulders_base * signed_detail
        ridge_values[i] = ridge_base * ridge_scale
        for axis in range(3):
            distance_gradient = distance_sign * plane_distance_gradients[i, axis]
            rift_gradient = rift_shape_d * distance_gradient
            ridge_gradient = (
                ridge_d * ridge_scale + ridge * ridge_strength * outer_d * signed_detail
            ) * distance_gradient
            if len(detail_weights) != 0:
                rift_gradient += (
                    rift_strength * shoulders * 2.0 * detail_weight_gradients[i, axis]
                )
                ridge_gradient += (
                    ridge
                    * ridge_strength
                    * outer
                    * 2.0
                    * detail_weight_gradients[i, axis]
                )
            rift_gradients[i, axis] = rift_height * (
                rift_gradient * divergence
                + rift_shape * divergence_gradients[i, axis] * divergence_chain
            )
            ridge_gradients[i, axis] = ridge_height * (
                ridge_gradient * divergence
                + ridge_shape * divergence_gradients[i, axis] * divergence_chain
            )
    return rift_values, rift_gradients, ridge_values, ridge_gradients


_divergent_responses_serial = njit(cache=True)(_divergent_responses_with_gradient)


@njit(cache=True, parallel=True)
def _divergent_responses_parallel(
    plane_distance: np.ndarray,
    divergence_values: np.ndarray,
    plane_distance_gradients: np.ndarray,
    divergence_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    rift_parameters: tuple[float, float],
    ridge_parameters: tuple[float, float, float],
    response_scale: float,
    rift_strength: float,
    ridge_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _divergent_responses_with_gradient(
        plane_distance,
        divergence_values,
        plane_distance_gradients,
        divergence_gradients,
        detail_weights,
        detail_weight_gradients,
        rift_parameters,
        ridge_parameters,
        response_scale,
        rift_strength,
        ridge_strength,
    )


def divergent_responses_with_gradient(
    plane_distance: np.ndarray,
    divergence_values: np.ndarray,
    plane_distance_gradients: np.ndarray,
    divergence_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    rift_parameters: tuple[float, float],
    ridge_parameters: tuple[float, float, float],
    response_scale: float,
    rift_strength: float,
    ridge_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unweighted rift values/gradients, then ridge values/gradients.

    Motion saturation and detail are included; material mixing and overlap
    weighting are not. Empty detail weights disable procedural detail.
    """
    kernel = _divergent_responses_serial
    if len(plane_distance) >= _PARALLEL_GRADIENT_RECORDS:
        kernel = _divergent_responses_parallel
    return kernel(
        plane_distance,
        divergence_values,
        plane_distance_gradients,
        divergence_gradients,
        detail_weights,
        detail_weight_gradients,
        rift_parameters,
        ridge_parameters,
        response_scale,
        rift_strength,
        ridge_strength,
    )


def divergent_responses(
    plane_distance: np.ndarray,
    divergence: np.ndarray,
    *,
    rift_parameters: tuple[float, float],
    ridge_parameters: tuple[float, float, float],
    response_scale: float,
    detail_weights: np.ndarray | None = None,
    rift_strength: float = 0.0,
    ridge_strength: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unweighted, saturated continental-rift and oceanic-ridge relief."""
    motion = saturating_response(divergence, scale=response_scale)
    distance = np.abs(plane_distance)
    rift_width, rift_height = rift_parameters
    ridge_width, ridge_height, ridge_axial = ridge_parameters

    rift_values = continental_rift_relief(distance, motion, rift_width, rift_height)
    ridge_values = oceanic_ridge_relief(
        distance,
        motion,
        ridge_width,
        ridge_height,
        axial_width_fraction=ridge_axial,
    )
    if detail_weights is not None:
        signed_detail = 2.0 * detail_weights - 1.0
        shoulders = continental_rift_relief(
            distance,
            motion,
            rift_width,
            rift_height,
            axial_depth_multiplier=0.0,
        )
        rift_values = rift_values + rift_strength * shoulders * signed_detail

        axial_width = ridge_width * ridge_axial
        outer = ridge_flank_weight(distance, axial_width)
        ridge_values = ridge_values * (1.0 + ridge_strength * outer * signed_detail)
    return rift_values, ridge_values


def divergent_relief(
    context: TectonicContextSample,
    *,
    config: DivergenceConfig,
    response_scale: float,
    ridge_weights: np.ndarray | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> np.ndarray:
    detail = detail_config
    rift, ridge = divergent_responses(
        context.plane_distance,
        context.divergence,
        rift_parameters=(config.rift.width_fraction, config.rift.height_fraction),
        ridge_parameters=(
            config.ridge.width_fraction,
            config.ridge.height_fraction,
            config.ridge_axial_width_fraction,
        ),
        response_scale=response_scale,
        detail_weights=ridge_weights,
        rift_strength=0.0 if detail is None else detail.rift_strength,
        ridge_strength=0.0 if detail is None else detail.ridge_strength,
    )
    return (
        context.continental_blend * rift + (1.0 - context.continental_blend) * ridge
    ) * context.influence


def divergent_relief_with_gradient(
    context: TectonicContextGradientSample,
    *,
    config: DivergenceConfig,
    response_scale: float,
    ridge_weights: ScalarSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarSample:
    source = context.sample
    weights, weight_gradients = _gradient_detail_arrays(ridge_weights)
    detail = detail_config
    rift, rg, ridge, hg = divergent_responses_with_gradient(
        source.plane_distance,
        source.divergence,
        context.plane_distance_gradients,
        context.divergence_gradients,
        weights,
        weight_gradients,
        (config.rift.width_fraction, config.rift.height_fraction),
        (
            config.ridge.width_fraction,
            config.ridge.height_fraction,
            config.ridge_axial_width_fraction,
        ),
        response_scale,
        0.0 if detail is None else detail.rift_strength,
        0.0 if detail is None else detail.ridge_strength,
    )
    material = ScalarSample(
        source.continental_blend, context.continental_blend_gradients
    )
    inverse = ScalarSample(1.0 - material.values, -material.gradients)
    blend = sum_scalar_samples(
        (
            multiply_scalar_samples(material, ScalarSample(rift, rg)),
            multiply_scalar_samples(inverse, ScalarSample(ridge, hg)),
        ),
        len(source.influence),
    )
    return multiply_scalar_samples(
        ScalarSample(source.influence, context.influence_gradients), blend
    )


def divergent_relief_with_hessian(
    context: TectonicContextHessianSample,
    *,
    config: DivergenceConfig,
    response_scale: float,
    ridge_weights: ScalarHessianSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarHessianSample:
    detail = detail_config
    rift, ridge = divergent_responses_with_hessian(
        context.plane_distance,
        context.divergence,
        rift_parameters=(config.rift.width_fraction, config.rift.height_fraction),
        ridge_parameters=(
            config.ridge.width_fraction,
            config.ridge.height_fraction,
            config.ridge_axial_width_fraction,
        ),
        response_scale=response_scale,
        detail_weights=ridge_weights,
        rift_strength=0.0 if detail is None else detail.rift_strength,
        ridge_strength=0.0 if detail is None else detail.ridge_strength,
    )
    inverse = ScalarHessianSample(
        1.0 - context.continental_blend.values,
        -context.continental_blend.gradients,
        -context.continental_blend.hessians,
    )
    blend = sum_scalar_hessian_samples(
        (
            multiply_scalar_hessian_samples(context.continental_blend, rift),
            multiply_scalar_hessian_samples(inverse, ridge),
        ),
        len(context.influence.values),
    )
    return multiply_scalar_hessian_samples(context.influence, blend)
