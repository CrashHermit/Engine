"""Convergent plate-boundary relief over interpreted pair context."""

from dataclasses import dataclass, field

import numpy as np

from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    multiply_scalar_hessian_samples,
    multiply_scalar_samples,
    sum_scalar_hessian_samples,
    sum_scalar_samples,
)
from src.worldgen.geology.collision import (
    CollisionConfig,
    collision_response,
    collision_response_with_gradient,
    collision_response_with_hessian,
)
from src.worldgen.geology.ridge_detail import (
    RidgeDetailConfig,
    _gradient_detail_arrays,
)
from src.worldgen.geology.subduction import (
    SubductionConfig,
    subduction_response,
    subduction_response_with_gradient,
    subduction_response_with_hessian,
)
from src.worldgen.geology.interaction import (
    TectonicContextGradientSample,
    TectonicContextHessianSample,
    TectonicContextSample,
)


@dataclass(frozen=True, slots=True)
class ConvergenceConfig:
    collision: CollisionConfig = field(default_factory=CollisionConfig)
    subduction: SubductionConfig = field(default_factory=SubductionConfig)


def convergent_relief(
    context: TectonicContextSample,
    *,
    config: ConvergenceConfig,
    response_scale: float,
    ridge_weights: np.ndarray | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> np.ndarray:
    """Blend collision and subduction contributions, applying overlap once."""
    collision = collision_response(
        context.plane_distance,
        context.convergence,
        parameters=(
            config.collision.profile.width_fraction,
            config.collision.profile.height_fraction,
            config.collision.crest_width_fraction,
        ),
        response_scale=response_scale,
        ridge_weights=ridge_weights,
        ridge_blend=0.0 if detail_config is None else detail_config.blend,
    )
    subduction = subduction_response(
        context.plane_distance,
        context.convergence,
        context.b_overrides_weight,
        parameters=(
            config.subduction.profile.width_fraction,
            config.subduction.profile.height_fraction,
            config.subduction.arc_height_multiplier,
            config.subduction.trench_depth_multiplier,
        ),
        response_scale=response_scale,
        detail_weights=ridge_weights,
        arc_strength=0.0 if detail_config is None else detail_config.arc_strength,
    )
    return context.continental_blend * (collision * context.influence) + (
        1.0 - context.continental_blend
    ) * (subduction * context.influence)


def convergent_relief_with_gradient(
    context: TectonicContextGradientSample,
    *,
    config: ConvergenceConfig,
    response_scale: float,
    ridge_weights: ScalarSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarSample:
    source = context.sample
    weights, weight_gradients = _gradient_detail_arrays(ridge_weights)
    detail = detail_config
    collision = ScalarSample(
        *collision_response_with_gradient(
            source.plane_distance,
            source.convergence,
            context.plane_distance_gradients,
            context.convergence_gradients,
            weights,
            weight_gradients,
            (
                config.collision.profile.width_fraction,
                config.collision.profile.height_fraction,
                config.collision.crest_width_fraction,
            ),
            response_scale,
            0.0 if detail is None else detail.blend,
        )
    )
    subduction = ScalarSample(
        *subduction_response_with_gradient(
            source.plane_distance,
            source.convergence,
            source.b_overrides_weight,
            context.plane_distance_gradients,
            context.convergence_gradients,
            context.b_overrides_weight_gradients,
            weights,
            weight_gradients,
            (
                config.subduction.profile.width_fraction,
                config.subduction.profile.height_fraction,
                config.subduction.arc_height_multiplier,
                config.subduction.trench_depth_multiplier,
            ),
            response_scale,
            0.0 if detail is None else detail.arc_strength,
        )
    )
    material = ScalarSample(
        source.continental_blend, context.continental_blend_gradients
    )
    influence = ScalarSample(source.influence, context.influence_gradients)
    inverse_material = ScalarSample(1.0 - material.values, -material.gradients)
    return sum_scalar_samples(
        (
            multiply_scalar_samples(
                material, multiply_scalar_samples(influence, collision)
            ),
            multiply_scalar_samples(
                inverse_material, multiply_scalar_samples(influence, subduction)
            ),
        ),
        len(source.influence),
    )


def convergent_relief_with_hessian(
    context: TectonicContextHessianSample,
    *,
    config: ConvergenceConfig,
    response_scale: float,
    ridge_weights: ScalarHessianSample | None = None,
    detail_config: RidgeDetailConfig | None = None,
) -> ScalarHessianSample:
    detail = detail_config
    collision = collision_response_with_hessian(
        context.plane_distance,
        context.convergence,
        parameters=(
            config.collision.profile.width_fraction,
            config.collision.profile.height_fraction,
            config.collision.crest_width_fraction,
        ),
        response_scale=response_scale,
        ridge_weights=ridge_weights,
        ridge_blend=0.0 if detail is None else detail.blend,
    )
    subduction = subduction_response_with_hessian(
        context.plane_distance,
        context.convergence,
        context.b_overrides_weight,
        parameters=(
            config.subduction.profile.width_fraction,
            config.subduction.profile.height_fraction,
            config.subduction.arc_height_multiplier,
            config.subduction.trench_depth_multiplier,
        ),
        response_scale=response_scale,
        detail_weights=ridge_weights,
        arc_strength=0.0 if detail is None else detail.arc_strength,
    )
    inverse_material = ScalarHessianSample(
        1.0 - context.continental_blend.values,
        -context.continental_blend.gradients,
        -context.continental_blend.hessians,
    )
    return sum_scalar_hessian_samples(
        (
            multiply_scalar_hessian_samples(
                context.continental_blend,
                multiply_scalar_hessian_samples(context.influence, collision),
            ),
            multiply_scalar_hessian_samples(
                inverse_material,
                multiply_scalar_hessian_samples(context.influence, subduction),
            ),
        ),
        len(context.influence.values),
    )
