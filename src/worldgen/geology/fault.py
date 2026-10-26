"""Shared compact fault attenuation and motion-response functions."""

from dataclasses import dataclass, field
import numpy as np
from numba import njit, prange
from numba.extending import register_jitable


from src.worldgen.geology.profile_config import ReliefProfileConfig


from src.worldgen.geology.interaction import (
    TectonicContextGradientSample,
    TectonicContextHessianSample,
    TectonicContextSample,
)
from src.worldgen.geology.ridge_detail import RidgeDetailConfig, _gradient_detail_arrays

from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    compose_scalar_hessian_sample,
    multiply_scalar_hessian_samples,
    multiply_scalar_samples,
    positive_power_scalar_hessian_sample,
    scale_scalar_hessian_sample,
    sum_scalar_hessian_samples,
)
from src.worldgen.utilities.curves import (
    saturating_response,
    saturating_response_derivative,
    saturating_response_second_derivative,
    smoothstep_derivative_scalar,
    smoothstep_scalar,
    smoothstep_second_derivative_scalar,
)


@dataclass(frozen=True, slots=True)
class FaultConfig:
    transform: ReliefProfileConfig = field(
        default_factory=lambda: ReliefProfileConfig(
            width_percent=3.6, height_percent=0.00785
        )
    )
    shear: ReliefProfileConfig = field(
        default_factory=lambda: ReliefProfileConfig(
            width_percent=3.6, height_percent=0.00392
        )
    )
    motion_smoothing_width: float = 0.01


@register_jitable
def fault_profile(distance: float, width: float) -> float:
    """Return compact smoothstep attenuation across a fault-relief width."""
    if width <= 0.0:
        return 0.0
    return smoothstep_scalar(1.0 - distance / width)


@register_jitable
def fault_profile_with_partials(
    distance: float, width: float
) -> tuple[float, float, float]:
    """Return attenuation and partials with respect to distance and width."""
    value = fault_profile(distance, width)
    if width <= 0.0:
        return value, 0.0, 0.0
    argument = 1.0 - distance / width
    slope = smoothstep_derivative_scalar(argument)
    return value, -slope / width, slope * distance / (width * width)


def fault_profile_with_hessian(
    plane_distance: ScalarHessianSample, width: float
) -> ScalarHessianSample:
    """Return the symmetric compact fault profile through Hessian order."""
    count = len(plane_distance.values)
    values = np.empty(count, dtype=np.float64)
    first = np.empty(count, dtype=np.float64)
    second = np.empty(count, dtype=np.float64)
    for index, signed_distance in enumerate(plane_distance.values):
        distance = abs(signed_distance)
        if width <= 0.0 or distance >= width:
            values[index] = 0.0
            first[index] = 0.0
            second[index] = 0.0
        else:
            position = 1.0 - distance / width
            values[index] = smoothstep_scalar(position)
            first[index] = (
                -np.sign(signed_distance)
                * smoothstep_derivative_scalar(position)
                / width
            )
            second[index] = smoothstep_second_derivative_scalar(position) / (
                width * width
            )
    return ScalarHessianSample(
        values,
        first[:, None] * plane_distance.gradients,
        first[:, None, None] * plane_distance.hessians
        + second[:, None, None]
        * plane_distance.gradients[:, :, None]
        * plane_distance.gradients[:, None, :],
    )


def _constant_hessian(value: float, count: int) -> ScalarHessianSample:
    return ScalarHessianSample(
        np.full(count, value, dtype=np.float64),
        np.zeros((count, 3), dtype=np.float64),
        np.zeros((count, 3, 3), dtype=np.float64),
    )


def _strength_with_hessian(
    normal: ScalarHessianSample,
    shear: ScalarHessianSample,
    smoothing: float,
    *,
    transform: bool,
) -> ScalarHessianSample:
    count = len(normal.values)
    squared_normal = multiply_scalar_hessian_samples(normal, normal)
    squared_normal = sum_scalar_hessian_samples(
        (squared_normal, _constant_hessian(smoothing * smoothing, count)), count
    )
    root = positive_power_scalar_hessian_sample(squared_normal, 0.5)
    denominator = sum_scalar_hessian_samples((root, shear), count)
    numerator = (
        multiply_scalar_hessian_samples(normal, shear)
        if transform
        else multiply_scalar_hessian_samples(shear, shear)
    )
    return multiply_scalar_hessian_samples(
        numerator, positive_power_scalar_hessian_sample(denominator, -1.0)
    )


def transform_strength_with_hessian(
    normal: ScalarHessianSample,
    shear: ScalarHessianSample,
    smoothing: float,
) -> ScalarHessianSample:
    """Return transform strength composed through Hessian order."""
    return _strength_with_hessian(normal, shear, smoothing, transform=True)


def shear_strength_with_hessian(
    normal: ScalarHessianSample,
    shear: ScalarHessianSample,
    smoothing: float,
) -> ScalarHessianSample:
    """Return pure-shear strength composed through Hessian order."""
    return _strength_with_hessian(normal, shear, smoothing, transform=False)


def fault_responses_with_hessian(
    plane_distance: ScalarHessianSample,
    closing: ScalarHessianSample,
    shear: ScalarHessianSample,
    *,
    transform_parameters: tuple[float, float, float],
    shear_parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
    detail_weights: ScalarHessianSample | None = None,
) -> tuple[ScalarHessianSample, ScalarHessianSample]:
    """Return unweighted transform and pure-shear relief through Hessian order."""
    return (
        transform_response_with_hessian(
            plane_distance,
            closing,
            shear,
            parameters=transform_parameters,
            smoothing=smoothing,
            response_scale=response_scale,
            detail_weights=detail_weights,
        ),
        shear_response_with_hessian(
            plane_distance,
            closing,
            shear,
            parameters=shear_parameters,
            smoothing=smoothing,
            response_scale=response_scale,
            detail_weights=detail_weights,
        ),
    )


@register_jitable
def transform_strength(
    normal: np.ndarray | float, shear: np.ndarray | float, smoothing: float
) -> np.ndarray | float:
    """Return signed transform response with smoothed normal magnitude."""
    denominator = np.sqrt(normal * normal + smoothing * smoothing) + shear
    return normal * shear / denominator


@register_jitable
def transform_strength_with_partials(
    normal: np.ndarray | float, shear: np.ndarray | float, smoothing: float
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Return transform response and partials by normal motion and shear."""
    root = np.sqrt(normal * normal + smoothing * smoothing)
    denominator = root + shear
    value = normal * shear / denominator
    d_normal = shear / denominator * (1.0 - normal * normal / (root * denominator))
    d_shear = normal / denominator * (1.0 - shear / denominator)
    return value, d_normal, d_shear


@register_jitable
def shear_strength(
    normal: np.ndarray | float, shear: np.ndarray | float, smoothing: float
) -> np.ndarray | float:
    """Return nonnegative shear response with smoothed normal magnitude."""
    denominator = np.sqrt(normal * normal + smoothing * smoothing) + shear
    return shear * shear / denominator


@register_jitable
def shear_strength_with_partials(
    normal: np.ndarray | float, shear: np.ndarray | float, smoothing: float
) -> tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Return shear response and partials by normal motion and shear."""
    root = np.sqrt(normal * normal + smoothing * smoothing)
    denominator = root + shear
    value = shear * shear / denominator
    d_normal = -(shear * shear) * normal / (root * denominator * denominator)
    d_shear = 2.0 * shear / denominator - shear * shear / (denominator * denominator)
    return value, d_normal, d_shear


@register_jitable
def fault_value(distance, parameters, peak):
    """Evaluate compact signed fault relief without temporary arrays."""
    width, height = parameters
    if distance >= width:
        return 0.0
    return fault_profile(distance, width) * peak * height


@njit(cache=True)
def fault_relief(
    distances: np.ndarray,
    strengths: np.ndarray,
    width: float,
    height: float,
) -> np.ndarray:
    """Evaluate compact fault relief for one signed or nonnegative strength."""
    result = np.empty(len(distances), dtype=np.float64)
    for i in range(len(distances)):
        result[i] = fault_value(distances[i], (width, height), strengths[i])
    return result


def fault_responses_with_gradient(
    plane_distance: np.ndarray,
    closing: np.ndarray,
    shear: np.ndarray,
    plane_distance_gradients: np.ndarray,
    closing_gradients: np.ndarray,
    shear_motion_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    transform_parameters: tuple[float, float, float],
    shear_parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unweighted transform values/gradients, then shear values/gradients.

    Motion saturation and detail are included; overlap weighting is not.
    ``closing`` is positive for convergence. Empty detail weights disable detail.
    """
    evaluator = _fault_responses_serial
    if len(plane_distance) >= 1024:
        evaluator = _fault_responses_parallel
    return evaluator(
        plane_distance,
        closing,
        shear,
        plane_distance_gradients,
        closing_gradients,
        shear_motion_gradients,
        detail_weights,
        detail_weight_gradients,
        transform_parameters,
        shear_parameters,
        smoothing,
        response_scale,
    )


@register_jitable
def _fault_response_row_with_gradient(
    signed_distance,
    closing,
    shear,
    distance_gradients,
    closing_gradients,
    shear_gradients,
    detail_weight,
    detail_gx,
    detail_gy,
    detail_gz,
    width,
    height,
    detail_strength,
    smoothing,
    response_scale,
    transform,
    has_detail,
):
    if transform:
        raw, raw_dn, raw_ds = transform_strength_with_partials(
            closing, shear, smoothing
        )
    else:
        raw, raw_dn, raw_ds = shear_strength_with_partials(closing, shear, smoothing)
    distance = abs(signed_distance)
    distance_sign = 0.0
    if signed_distance > 0.0:
        distance_sign = 1.0
    elif signed_distance < 0.0:
        distance_sign = -1.0
    profile, profile_d, _ = fault_profile_with_partials(distance, width)
    factor = 1.0
    if has_detail:
        factor += detail_strength * (2.0 * detail_weight - 1.0)
    motion = saturating_response(raw, scale=response_scale)
    motion_chain = saturating_response_derivative(raw, scale=response_scale)
    value = profile * (motion * factor) * height
    motion_gradient_x = (
        raw_dn * closing_gradients[0] + raw_ds * shear_gradients[0]
    ) * motion_chain
    motion_gradient_y = (
        raw_dn * closing_gradients[1] + raw_ds * shear_gradients[1]
    ) * motion_chain
    motion_gradient_z = (
        raw_dn * closing_gradients[2] + raw_ds * shear_gradients[2]
    ) * motion_chain
    factor_gradient_x = detail_strength * 2.0 * detail_gx if has_detail else 0.0
    factor_gradient_y = detail_strength * 2.0 * detail_gy if has_detail else 0.0
    factor_gradient_z = detail_strength * 2.0 * detail_gz if has_detail else 0.0
    gx = (
        height
        * factor
        * (
            profile_d * distance_sign * distance_gradients[0] * motion
            + profile * motion_gradient_x
        )
        + profile * motion * height * factor_gradient_x
    )
    gy = (
        height
        * factor
        * (
            profile_d * distance_sign * distance_gradients[1] * motion
            + profile * motion_gradient_y
        )
        + profile * motion * height * factor_gradient_y
    )
    gz = (
        height
        * factor
        * (
            profile_d * distance_sign * distance_gradients[2] * motion
            + profile * motion_gradient_z
        )
        + profile * motion * height * factor_gradient_z
    )
    return value, gx, gy, gz


@register_jitable(inline="always")
def _fault_response_family_with_gradient(
    plane_distance,
    closing,
    shear,
    plane_distance_gradients,
    closing_gradients,
    shear_motion_gradients,
    detail_weights,
    detail_weight_gradients,
    parameters,
    smoothing,
    response_scale,
    transform,
):
    count = len(plane_distance)
    values = np.empty(count, dtype=np.float64)
    gradients = np.empty((count, 3), dtype=np.float64)
    width, height, detail_strength = parameters
    has_detail = len(detail_weights) != 0
    for i in prange(count):
        detail_weight = 0.0
        detail_gx = detail_gy = detail_gz = 0.0
        if has_detail:
            detail_weight = detail_weights[i]
            detail_gx = detail_weight_gradients[i, 0]
            detail_gy = detail_weight_gradients[i, 1]
            detail_gz = detail_weight_gradients[i, 2]
        value, gx, gy, gz = _fault_response_row_with_gradient(
            plane_distance[i],
            closing[i],
            shear[i],
            plane_distance_gradients[i],
            closing_gradients[i],
            shear_motion_gradients[i],
            detail_weight,
            detail_gx,
            detail_gy,
            detail_gz,
            width,
            height,
            detail_strength,
            smoothing,
            response_scale,
            transform,
            has_detail,
        )
        values[i] = value
        gradients[i, 0] = gx
        gradients[i, 1] = gy
        gradients[i, 2] = gz
    return values, gradients


@register_jitable(inline="always")
def _fault_responses_with_gradient(
    plane_distance,
    closing,
    shear,
    plane_distance_gradients,
    closing_gradients,
    shear_motion_gradients,
    detail_weights,
    detail_weight_gradients,
    transform_parameters,
    shear_parameters,
    smoothing,
    response_scale,
):
    count = len(plane_distance)
    transform_values = np.empty(count, dtype=np.float64)
    transform_gradients = np.empty((count, 3), dtype=np.float64)
    shear_values = np.empty(count, dtype=np.float64)
    shear_gradients = np.empty((count, 3), dtype=np.float64)
    has_detail = len(detail_weights) != 0
    transform_width, transform_height, transform_detail = transform_parameters
    shear_width, shear_height, shear_detail = shear_parameters
    for i in prange(count):
        detail_weight = 0.0
        detail_gx = detail_gy = detail_gz = 0.0
        if has_detail:
            detail_weight = detail_weights[i]
            detail_gx = detail_weight_gradients[i, 0]
            detail_gy = detail_weight_gradients[i, 1]
            detail_gz = detail_weight_gradients[i, 2]
        tv, tgx, tgy, tgz = _fault_response_row_with_gradient(
            plane_distance[i],
            closing[i],
            shear[i],
            plane_distance_gradients[i],
            closing_gradients[i],
            shear_motion_gradients[i],
            detail_weight,
            detail_gx,
            detail_gy,
            detail_gz,
            transform_width,
            transform_height,
            transform_detail,
            smoothing,
            response_scale,
            True,
            has_detail,
        )
        sv, sgx, sgy, sgz = _fault_response_row_with_gradient(
            plane_distance[i],
            closing[i],
            shear[i],
            plane_distance_gradients[i],
            closing_gradients[i],
            shear_motion_gradients[i],
            detail_weight,
            detail_gx,
            detail_gy,
            detail_gz,
            shear_width,
            shear_height,
            shear_detail,
            smoothing,
            response_scale,
            False,
            has_detail,
        )
        transform_values[i] = tv
        transform_gradients[i, 0] = tgx
        transform_gradients[i, 1] = tgy
        transform_gradients[i, 2] = tgz
        shear_values[i] = sv
        shear_gradients[i, 0] = sgx
        shear_gradients[i, 1] = sgy
        shear_gradients[i, 2] = sgz
    return transform_values, transform_gradients, shear_values, shear_gradients


_fault_response_family_serial = njit(cache=True)(_fault_response_family_with_gradient)
_fault_response_family_parallel = njit(cache=True, parallel=True)(
    _fault_response_family_with_gradient
)
_fault_responses_serial = njit(cache=True)(_fault_responses_with_gradient)
_fault_responses_parallel = njit(cache=True, parallel=True)(
    _fault_responses_with_gradient
)


def transform_response_with_gradient(
    plane_distance: np.ndarray,
    closing: np.ndarray,
    shear: np.ndarray,
    plane_distance_gradients: np.ndarray,
    closing_gradients: np.ndarray,
    shear_motion_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unweighted transform-relief values and gradients."""
    kernel = _fault_response_family_serial
    if len(plane_distance) >= 1024:
        kernel = _fault_response_family_parallel
    return kernel(
        plane_distance,
        closing,
        shear,
        plane_distance_gradients,
        closing_gradients,
        shear_motion_gradients,
        detail_weights,
        detail_weight_gradients,
        parameters,
        smoothing,
        response_scale,
        True,
    )


def shear_response_with_gradient(
    plane_distance: np.ndarray,
    closing: np.ndarray,
    shear: np.ndarray,
    plane_distance_gradients: np.ndarray,
    closing_gradients: np.ndarray,
    shear_motion_gradients: np.ndarray,
    detail_weights: np.ndarray,
    detail_weight_gradients: np.ndarray,
    parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unweighted pure-shear-relief values and gradients."""
    kernel = _fault_response_family_serial
    if len(plane_distance) >= 1024:
        kernel = _fault_response_family_parallel
    return kernel(
        plane_distance,
        closing,
        shear,
        plane_distance_gradients,
        closing_gradients,
        shear_motion_gradients,
        detail_weights,
        detail_weight_gradients,
        parameters,
        smoothing,
        response_scale,
        False,
    )


@njit(cache=True)
def _fault_response_values(
    plane_distance,
    closing,
    shear,
    detail_weights,
    parameters,
    smoothing,
    response_scale,
    transform,
):
    count = len(plane_distance)
    values = np.empty(count, dtype=np.float64)
    width, height, detail_strength = parameters
    for i in range(count):
        if transform:
            raw = transform_strength(closing[i], shear[i], smoothing)
        else:
            raw = shear_strength(closing[i], shear[i], smoothing)
        factor = 1.0
        if len(detail_weights) != 0:
            factor += detail_strength * (2.0 * detail_weights[i] - 1.0)
        motion = saturating_response(raw, scale=response_scale)
        values[i] = (
            fault_profile(abs(plane_distance[i]), width) * (motion * factor) * height
        )
    return values


def transform_response(
    plane_distance: np.ndarray,
    closing: np.ndarray,
    shear: np.ndarray,
    *,
    parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
    detail_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return unweighted transform relief, including saturation and detail."""
    if detail_weights is None:
        detail_weights = np.empty(0, dtype=np.float64)
    return _fault_response_values(
        plane_distance,
        closing,
        shear,
        detail_weights,
        parameters,
        smoothing,
        response_scale,
        True,
    )


def shear_response(
    plane_distance: np.ndarray,
    closing: np.ndarray,
    shear: np.ndarray,
    *,
    parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
    detail_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return unweighted pure-shear relief, including saturation and detail."""
    if detail_weights is None:
        detail_weights = np.empty(0, dtype=np.float64)
    return _fault_response_values(
        plane_distance,
        closing,
        shear,
        detail_weights,
        parameters,
        smoothing,
        response_scale,
        False,
    )


def _fault_response_with_hessian(
    plane_distance: ScalarHessianSample,
    raw_motion: ScalarHessianSample,
    parameters: tuple[float, float, float],
    response_scale: float,
    detail_weights: ScalarHessianSample | None,
) -> ScalarHessianSample:
    count = len(plane_distance.values)
    width, height, detail_strength = parameters
    profile = fault_profile_with_hessian(plane_distance, width)
    motion = compose_scalar_hessian_sample(
        raw_motion,
        saturating_response(raw_motion.values, response_scale),
        saturating_response_derivative(raw_motion.values, response_scale),
        saturating_response_second_derivative(raw_motion.values, response_scale),
    )
    if detail_weights is None:
        factor = _constant_hessian(1.0, count)
    else:
        centered = compose_scalar_hessian_sample(
            detail_weights,
            2.0 * detail_weights.values - 1.0,
            np.full(count, 2.0),
            np.zeros(count),
        )
        factor = sum_scalar_hessian_samples(
            (
                _constant_hessian(1.0, count),
                scale_scalar_hessian_sample(centered, detail_strength),
            ),
            count,
        )
    response = multiply_scalar_hessian_samples(profile, motion)
    return scale_scalar_hessian_sample(
        multiply_scalar_hessian_samples(response, factor), height
    )


def transform_response_with_hessian(
    plane_distance: ScalarHessianSample,
    closing: ScalarHessianSample,
    shear: ScalarHessianSample,
    *,
    parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
    detail_weights: ScalarHessianSample | None = None,
) -> ScalarHessianSample:
    """Return unweighted transform-relief values, gradients, and Hessians."""
    raw = transform_strength_with_hessian(closing, shear, smoothing)
    return _fault_response_with_hessian(
        plane_distance, raw, parameters, response_scale, detail_weights
    )


def shear_response_with_hessian(
    plane_distance: ScalarHessianSample,
    closing: ScalarHessianSample,
    shear: ScalarHessianSample,
    *,
    parameters: tuple[float, float, float],
    smoothing: float,
    response_scale: float,
    detail_weights: ScalarHessianSample | None = None,
) -> ScalarHessianSample:
    """Return unweighted pure-shear-relief values, gradients, and Hessians."""
    raw = shear_strength_with_hessian(closing, shear, smoothing)
    return _fault_response_with_hessian(
        plane_distance, raw, parameters, response_scale, detail_weights
    )


def transform_boundary_relief(
    context: TectonicContextSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: np.ndarray | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> np.ndarray:
    return (
        transform_response(
            context.plane_distance,
            context.convergence - context.divergence,
            context.shear,
            parameters=(
                config.transform.width_fraction,
                config.transform.height_fraction,
                0.0 if detail_config is None else detail_config.transform_strength,
            ),
            smoothing=config.motion_smoothing_width,
            response_scale=response_scale,
            detail_weights=ridge_weights,
        )
        * context.influence
    )


def shear_boundary_relief(
    context: TectonicContextSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: np.ndarray | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> np.ndarray:
    return (
        shear_response(
            context.plane_distance,
            context.convergence - context.divergence,
            context.shear,
            parameters=(
                config.shear.width_fraction,
                config.shear.height_fraction,
                0.0 if detail_config is None else detail_config.shear_strength,
            ),
            smoothing=config.motion_smoothing_width,
            response_scale=response_scale,
            detail_weights=ridge_weights,
        )
        * context.influence
    )


def fault_reliefs_with_gradient(
    context: TectonicContextGradientSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> tuple[ScalarSample, ScalarSample]:
    source = context.sample
    weights, weight_gradients = _gradient_detail_arrays(ridge_weights)
    detail = detail_config
    transform, tg, shear, sg = fault_responses_with_gradient(
        source.plane_distance,
        source.convergence - source.divergence,
        source.shear,
        context.plane_distance_gradients,
        context.convergence_gradients - context.divergence_gradients,
        context.shear_gradients,
        weights,
        weight_gradients,
        (
            config.transform.width_fraction,
            config.transform.height_fraction,
            0.0 if detail is None else detail.transform_strength,
        ),
        (
            config.shear.width_fraction,
            config.shear.height_fraction,
            0.0 if detail is None else detail.shear_strength,
        ),
        config.motion_smoothing_width,
        response_scale,
    )
    influence = ScalarSample(source.influence, context.influence_gradients)
    return (
        multiply_scalar_samples(influence, ScalarSample(transform, tg)),
        multiply_scalar_samples(influence, ScalarSample(shear, sg)),
    )


def _fault_family_gradient(
    context: TectonicContextGradientSample,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarSample | None,
    detail_config: RidgeDetailConfig | None,
    transform: bool,
) -> ScalarSample:
    source = context.sample
    weights, wg = _gradient_detail_arrays(ridge_weights)
    profile = config.transform if transform else config.shear
    strength = (
        0.0
        if detail_config is None
        else (
            detail_config.transform_strength
            if transform
            else detail_config.shear_strength
        )
    )
    response = (
        transform_response_with_gradient if transform else shear_response_with_gradient
    )
    values, gradients = response(
        source.plane_distance,
        source.convergence - source.divergence,
        source.shear,
        context.plane_distance_gradients,
        context.convergence_gradients - context.divergence_gradients,
        context.shear_gradients,
        weights,
        wg,
        (profile.width_fraction, profile.height_fraction, strength),
        config.motion_smoothing_width,
        response_scale,
    )
    return multiply_scalar_samples(
        ScalarSample(source.influence, context.influence_gradients),
        ScalarSample(values, gradients),
    )


def fault_reliefs_with_hessian(
    context: TectonicContextHessianSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarHessianSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> tuple[ScalarHessianSample, ScalarHessianSample]:
    closing = ScalarHessianSample(
        context.convergence.values - context.divergence.values,
        context.convergence.gradients - context.divergence.gradients,
        context.convergence.hessians - context.divergence.hessians,
    )
    detail = detail_config
    transform, shear = fault_responses_with_hessian(
        context.plane_distance,
        closing,
        context.shear,
        transform_parameters=(
            config.transform.width_fraction,
            config.transform.height_fraction,
            0.0 if detail is None else detail.transform_strength,
        ),
        shear_parameters=(
            config.shear.width_fraction,
            config.shear.height_fraction,
            0.0 if detail is None else detail.shear_strength,
        ),
        smoothing=config.motion_smoothing_width,
        response_scale=response_scale,
        detail_weights=ridge_weights,
    )
    return (
        multiply_scalar_hessian_samples(context.influence, transform),
        multiply_scalar_hessian_samples(context.influence, shear),
    )


def _fault_family_hessian(
    context: TectonicContextHessianSample,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarHessianSample | None,
    detail_config: RidgeDetailConfig | None,
    transform: bool,
) -> ScalarHessianSample:
    profile = config.transform if transform else config.shear
    strength = (
        0.0
        if detail_config is None
        else (
            detail_config.transform_strength
            if transform
            else detail_config.shear_strength
        )
    )
    response = (
        transform_response_with_hessian if transform else shear_response_with_hessian
    )
    closing = ScalarHessianSample(
        context.convergence.values - context.divergence.values,
        context.convergence.gradients - context.divergence.gradients,
        context.convergence.hessians - context.divergence.hessians,
    )
    result = response(
        context.plane_distance,
        closing,
        context.shear,
        parameters=(profile.width_fraction, profile.height_fraction, strength),
        smoothing=config.motion_smoothing_width,
        response_scale=response_scale,
        detail_weights=ridge_weights,
    )
    return multiply_scalar_hessian_samples(context.influence, result)


def transform_boundary_relief_with_gradient(
    context: TectonicContextGradientSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarSample:
    return _fault_family_gradient(
        context, config, response_scale, ridge_weights, detail_config, True
    )


def shear_boundary_relief_with_gradient(
    context: TectonicContextGradientSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarSample:
    return _fault_family_gradient(
        context, config, response_scale, ridge_weights, detail_config, False
    )


def transform_boundary_relief_with_hessian(
    context: TectonicContextHessianSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarHessianSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarHessianSample:
    return _fault_family_hessian(
        context, config, response_scale, ridge_weights, detail_config, True
    )


def shear_boundary_relief_with_hessian(
    context: TectonicContextHessianSample,
    *,
    config: FaultConfig,
    response_scale: float,
    ridge_weights: ScalarHessianSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarHessianSample:
    return _fault_family_hessian(
        context, config, response_scale, ridge_weights, detail_config, False
    )
