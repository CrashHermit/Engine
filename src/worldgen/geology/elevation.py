"""Private evaluation of geological elevation and relief fields."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.worldgen.field.differential import (
    ScalarSample,
    ScalarHessianSample,
    VectorSample,
    VectorHessianSample,
    sum_scalar_samples,
    sum_scalar_hessian_samples,
    sum_indexed_scalar_values,
    sum_indexed_scalar_samples,
    sum_indexed_scalar_hessian_samples,
)
from src.worldgen.geology.inputs import (
    PreparedGeologyInputs,
    PreparedGeologyGradientInputs,
    PreparedGeologyHessianInputs,
    _prepare_inputs,
    _prepare_inputs_with_gradient,
    _prepare_inputs_with_hessian,
)
from src.worldgen.geology.convergence import (
    convergent_relief,
    convergent_relief_with_gradient,
    convergent_relief_with_hessian,
)
from src.worldgen.geology.divergence import (
    divergent_relief,
    divergent_relief_with_gradient,
    divergent_relief_with_hessian,
)
from src.worldgen.geology.fault import (
    transform_boundary_relief,
    transform_boundary_relief_with_gradient,
    transform_boundary_relief_with_hessian,
    shear_boundary_relief,
    shear_boundary_relief_with_gradient,
    shear_boundary_relief_with_hessian,
    fault_reliefs_with_gradient,
    fault_reliefs_with_hessian,
)
from src.worldgen.geology.model import (
    SourceReliefSample,
    SourceReliefGradientSample,
    SourceReliefHessianSample,
    ElevationResult,
    ElevationGradientResult,
    ElevationHessianResult,
)
from src.worldgen.geometry.differential import (
    pullback_covectors,
    pullback_scalar_hessians,
)

if TYPE_CHECKING:
    from src.worldgen.geology.field import _GeologyProcesses


def _zero_values(count: int) -> np.ndarray:
    values = np.zeros(count, dtype=np.float64)
    values.setflags(write=False)
    return values


def _zero_gradient(count: int) -> ScalarSample:
    return ScalarSample(np.zeros(count), np.zeros((count, 3)))


def _zero_hessian(count: int) -> ScalarHessianSample:
    return ScalarHessianSample(
        np.zeros(count), np.zeros((count, 3)), np.zeros((count, 3, 3))
    )


def _pullback_gradient(sample: ScalarSample, transform: VectorSample) -> ScalarSample:
    return ScalarSample(
        sample.values, pullback_covectors(sample.gradients, transform.jacobians)
    )


def _pullback_hessian(
    sample: ScalarHessianSample, transform: VectorHessianSample
) -> ScalarHessianSample:
    return ScalarHessianSample(
        sample.values,
        pullback_covectors(sample.gradients, transform.jacobians),
        pullback_scalar_hessians(
            sample.gradients, sample.hessians, transform.jacobians, transform.hessians
        ),
    )


def _aligned_detail(
    processes: _GeologyProcesses, points: np.ndarray, indices: np.ndarray
) -> np.ndarray | None:
    if processes.ridge_detail is None:
        return None
    sample = processes.ridge_detail.sample(points)
    return sample[indices]


def _pair_reliefs(
    processes: _GeologyProcesses, points: np.ndarray, prepared: PreparedGeologyInputs
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    detail = _aligned_detail(processes, points, prepared.motion.query_indices)
    detail_config = (
        None if processes.ridge_detail is None else processes.ridge_detail.config
    )
    convergent = convergent_relief(
        prepared.context,
        config=processes.config.convergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    divergent = divergent_relief(
        prepared.context,
        config=processes.config.divergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    transform = transform_boundary_relief(
        prepared.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    shear = shear_boundary_relief(
        prepared.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    total = ((convergent + divergent) + transform) + shear
    total.setflags(write=False)
    return convergent, divergent, transform, shear, total


def _sample_source_tectonic_total(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> np.ndarray:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_values(0)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    indices = inputs.motion.query_indices
    local = (
        sum_indexed_scalar_values(
            indices, _pair_reliefs(processes, points, inputs)[4], len(points)
        )
        if len(indices)
        else _zero_values(len(points))
    )
    result = local + processes.regional.sample_source(points)
    result.setflags(write=False)
    return result


def _sample_source_convergent(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> np.ndarray:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_values(0)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_values(len(points))
    detail = _aligned_detail(processes, points, indices)
    pairs = convergent_relief(
        inputs.context,
        config=processes.config.convergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_values(indices, pairs, len(points))


def _sample_source_divergent(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> np.ndarray:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_values(0)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_values(len(points))
    detail = _aligned_detail(processes, points, indices)
    pairs = divergent_relief(
        inputs.context,
        config=processes.config.divergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_values(indices, pairs, len(points))


def _sample_source_transform(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> np.ndarray:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_values(0)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_values(len(points))
    detail = _aligned_detail(processes, points, indices)
    pairs = transform_boundary_relief(
        inputs.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_values(indices, pairs, len(points))


def _sample_source_shear(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> np.ndarray:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_values(0)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_values(len(points))
    detail = _aligned_detail(processes, points, indices)
    pairs = shear_boundary_relief(
        inputs.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_values(indices, pairs, len(points))


def _sample_source_total(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> np.ndarray:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_values(0)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    tectonic = _sample_source_tectonic_total(processes, points, prepared=inputs)
    coastal = processes.coastal.sample_from_weight(
        points, inputs.material.continental_weight
    )
    total = coastal + tectonic
    total.setflags(write=False)
    return total


def _sample_source_components(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyInputs | None = None,
) -> SourceReliefSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        empty = _zero_values(0)
        return SourceReliefSample(empty, empty, empty, empty, empty, empty, empty)
    inputs = (
        _prepare_inputs(processes.sources, points) if prepared is None else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        convergent = divergent = transform = shear = tectonic = _zero_values(
            len(points)
        )
    else:
        pairs = _pair_reliefs(processes, points, inputs)
        convergent, divergent, transform, shear, tectonic = (
            sum_indexed_scalar_values(indices, pair, len(points)) for pair in pairs
        )
    tectonic = tectonic + processes.regional.sample_source(points)
    tectonic.setflags(write=False)
    coastal = processes.coastal.sample_from_weight(
        points, inputs.material.continental_weight
    )
    total = coastal + tectonic
    total.setflags(write=False)
    return SourceReliefSample(
        coastal, convergent, divergent, transform, shear, tectonic, total
    )


def _sample_elevation_components(
    processes: _GeologyProcesses,
    positions: np.ndarray,
    *,
    source_positions: np.ndarray | None = None,
    prepared: PreparedGeologyInputs | None = None,
) -> ElevationResult:
    points = np.asarray(positions, dtype=np.float64)
    if len(points) == 0:
        empty = _zero_values(0)
        return ElevationResult(
            empty, empty, empty, empty, empty, empty, empty, empty, empty, empty, empty
        )
    source_points = (
        processes.sources.warp.sample(points)
        if source_positions is None
        else source_positions
    )
    source = _sample_source_components(processes, source_points, prepared=prepared)
    volcanic = processes.volcanism.sample(points)
    impact = processes.impact.sample(points)
    variation = processes.variation.sample(points)
    coastal_elevation = source.coastal_elevation
    convergent_relief = source.convergent_relief
    divergent_relief = source.divergent_relief
    transform_relief = source.transform_relief
    shear_relief = source.shear_relief
    tectonic_relief = source.tectonic_relief
    total = source.total
    elevation = ((total + volcanic.relief) + impact) + variation
    elevation.setflags(write=False)
    return ElevationResult(
        coastal_elevation=coastal_elevation,
        volcanic_strength=volcanic.strength,
        volcanic_relief=volcanic.relief,
        convergent_relief=convergent_relief,
        divergent_relief=divergent_relief,
        transform_relief=transform_relief,
        shear_relief=shear_relief,
        tectonic_relief=tectonic_relief,
        impact_relief=impact,
        terrain_variation=variation,
        elevation=elevation,
    )


def _sample_elevation(
    processes: _GeologyProcesses, positions: np.ndarray
) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        source_points = processes.sources.warp.sample(block)
        result = _sample_source_total(processes, source_points)
        result = (
            (result + processes.volcanism.sample(block).relief)
            + processes.impact.sample(block)
        ) + processes.variation.sample(block)
        values[start:stop] = result
    values.setflags(write=False)
    return values


def _sample_tectonic_total(
    processes: _GeologyProcesses, positions: np.ndarray
) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        source_points = processes.sources.warp.sample(block)
        result = _sample_source_tectonic_total(processes, source_points)
        values[start:stop] = result
    values.setflags(write=False)
    return values


def _sample_convergent(
    processes: _GeologyProcesses, positions: np.ndarray
) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        source_points = processes.sources.warp.sample(block)
        result = _sample_source_convergent(processes, source_points)
        values[start:stop] = result
    values.setflags(write=False)
    return values


def _sample_divergent(
    processes: _GeologyProcesses, positions: np.ndarray
) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        source_points = processes.sources.warp.sample(block)
        result = _sample_source_divergent(processes, source_points)
        values[start:stop] = result
    values.setflags(write=False)
    return values


def _sample_transform(
    processes: _GeologyProcesses, positions: np.ndarray
) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        source_points = processes.sources.warp.sample(block)
        result = _sample_source_transform(processes, source_points)
        values[start:stop] = result
    values.setflags(write=False)
    return values


def _sample_shear(processes: _GeologyProcesses, positions: np.ndarray) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        source_points = processes.sources.warp.sample(block)
        result = _sample_source_shear(processes, source_points)
        values[start:stop] = result
    values.setflags(write=False)
    return values


def _aligned_detail_with_gradient(
    processes: _GeologyProcesses, points: np.ndarray, indices: np.ndarray
) -> ScalarSample | None:
    if processes.ridge_detail is None:
        return None
    sample = processes.ridge_detail.sample_with_gradient(points)
    return ScalarSample(sample.values[indices], sample.gradients[indices])


def _pair_reliefs_with_gradient(
    processes: _GeologyProcesses,
    points: np.ndarray,
    prepared: PreparedGeologyGradientInputs,
) -> tuple[ScalarSample, ScalarSample, ScalarSample, ScalarSample, ScalarSample]:
    detail = _aligned_detail_with_gradient(
        processes, points, prepared.motion.sample.query_indices
    )
    detail_config = (
        None if processes.ridge_detail is None else processes.ridge_detail.config
    )
    convergent = convergent_relief_with_gradient(
        prepared.context,
        config=processes.config.convergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    divergent = divergent_relief_with_gradient(
        prepared.context,
        config=processes.config.divergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    transform, shear = fault_reliefs_with_gradient(
        prepared.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    total = sum_scalar_samples(
        (convergent, divergent, transform, shear),
        len(prepared.motion.sample.query_indices),
    )
    return convergent, divergent, transform, shear, total


def _sample_source_tectonic_total_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ScalarSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_gradient(0)
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.sample.query_indices
    local = (
        sum_indexed_scalar_samples(
            indices,
            _pair_reliefs_with_gradient(processes, points, inputs)[4],
            len(points),
        )
        if len(indices)
        else _zero_gradient(len(points))
    )
    return _add_regional_gradient(processes, points, local)


def _add_regional_gradient(processes, points, local):
    regional = processes.regional.sample_source_gradient(points)
    return sum_scalar_samples((local, regional), len(points))


def _sample_source_convergent_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ScalarSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_gradient(0)
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.sample.query_indices
    if len(indices) == 0:
        return _zero_gradient(len(points))
    detail = _aligned_detail_with_gradient(processes, points, indices)
    pairs = convergent_relief_with_gradient(
        inputs.context,
        config=processes.config.convergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_samples(indices, pairs, len(points))


def _sample_source_divergent_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ScalarSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_gradient(0)
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.sample.query_indices
    if len(indices) == 0:
        return _zero_gradient(len(points))
    detail = _aligned_detail_with_gradient(processes, points, indices)
    pairs = divergent_relief_with_gradient(
        inputs.context,
        config=processes.config.divergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_samples(indices, pairs, len(points))


def _sample_source_transform_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ScalarSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_gradient(0)
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.sample.query_indices
    if len(indices) == 0:
        return _zero_gradient(len(points))
    detail = _aligned_detail_with_gradient(processes, points, indices)
    pairs = transform_boundary_relief_with_gradient(
        inputs.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_samples(indices, pairs, len(points))


def _sample_source_shear_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ScalarSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_gradient(0)
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.sample.query_indices
    if len(indices) == 0:
        return _zero_gradient(len(points))
    detail = _aligned_detail_with_gradient(processes, points, indices)
    pairs = shear_boundary_relief_with_gradient(
        inputs.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_samples(indices, pairs, len(points))


def _sample_source_total_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ScalarSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_gradient(0)
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    tectonic = _sample_source_tectonic_total_with_gradient(
        processes, points, prepared=inputs
    )
    coastal = processes.coastal.sample_from_weight_with_gradient(
        points,
        ScalarSample(inputs.material.continental_weight, inputs.material_gradients),
    )
    return ScalarSample(
        coastal.values + tectonic.values, coastal.gradients + tectonic.gradients
    )


def _sample_source_components_with_gradient(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> SourceReliefGradientSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        empty = _zero_gradient(0)
        return SourceReliefGradientSample(
            empty, empty, empty, empty, empty, empty, empty
        )
    inputs = (
        _prepare_inputs_with_gradient(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.sample.query_indices
    if len(indices) == 0:
        convergent = divergent = transform = shear = tectonic = _zero_gradient(
            len(points)
        )
    else:
        pairs = _pair_reliefs_with_gradient(processes, points, inputs)
        convergent, divergent, transform, shear, tectonic = (
            sum_indexed_scalar_samples(indices, pair, len(points)) for pair in pairs
        )
    tectonic = _add_regional_gradient(processes, points, tectonic)
    coastal = processes.coastal.sample_from_weight_with_gradient(
        points,
        ScalarSample(inputs.material.continental_weight, inputs.material_gradients),
    )
    total = ScalarSample(
        coastal.values + tectonic.values, coastal.gradients + tectonic.gradients
    )
    return SourceReliefGradientSample(
        coastal, convergent, divergent, transform, shear, tectonic, total
    )


def _sample_elevation_components_with_gradient(
    processes: _GeologyProcesses,
    positions: np.ndarray,
    *,
    source_transform: VectorSample | None = None,
    prepared: PreparedGeologyGradientInputs | None = None,
) -> ElevationGradientResult:
    points = np.asarray(positions, dtype=np.float64)
    if len(points) == 0:
        empty = _zero_gradient(0)
        return ElevationGradientResult(
            empty, empty, empty, empty, empty, empty, empty, empty, empty, empty, empty
        )
    transformed = (
        processes.sources.warp.sample_with_jacobian(points)
        if source_transform is None
        else source_transform
    )
    source_points = transformed.values
    source = _sample_source_components_with_gradient(
        processes, source_points, prepared=prepared
    )
    volcanic = processes.volcanism.sample_with_gradient(points)
    impact = processes.impact.sample_with_gradient(points)
    variation = processes.variation.sample_with_gradient(points)
    coastal_elevation = _pullback_gradient(source.coastal_elevation, transformed)
    convergent_relief = _pullback_gradient(source.convergent_relief, transformed)
    divergent_relief = _pullback_gradient(source.divergent_relief, transformed)
    transform_relief = _pullback_gradient(source.transform_relief, transformed)
    shear_relief = _pullback_gradient(source.shear_relief, transformed)
    tectonic_relief = _pullback_gradient(source.tectonic_relief, transformed)
    total = _pullback_gradient(source.total, transformed)
    elevation = sum_scalar_samples(
        (total, volcanic.relief, impact, variation), len(points)
    )
    return ElevationGradientResult(
        coastal_elevation=coastal_elevation,
        volcanic_strength=volcanic.strength,
        volcanic_relief=volcanic.relief,
        convergent_relief=convergent_relief,
        divergent_relief=divergent_relief,
        transform_relief=transform_relief,
        shear_relief=shear_relief,
        tectonic_relief=tectonic_relief,
        impact_relief=impact,
        terrain_variation=variation,
        elevation=elevation,
    )


def _sample_elevation_with_gradient(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_jacobian(block)
        source = _sample_source_total_with_gradient(processes, transformed.values)
        result = _pullback_gradient(source, transformed)
        result = sum_scalar_samples(
            (
                result,
                processes.volcanism.sample_with_gradient(block).relief,
                processes.impact.sample_with_gradient(block),
                processes.variation.sample_with_gradient(block),
            ),
            len(block),
        )
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
    return ScalarSample(values, gradients)


def _sample_tectonic_total_with_gradient(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_jacobian(block)
        source = _sample_source_tectonic_total_with_gradient(
            processes, transformed.values
        )
        result = _pullback_gradient(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
    return ScalarSample(values, gradients)


def _sample_convergent_with_gradient(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_jacobian(block)
        source = _sample_source_convergent_with_gradient(processes, transformed.values)
        result = _pullback_gradient(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
    return ScalarSample(values, gradients)


def _sample_divergent_with_gradient(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_jacobian(block)
        source = _sample_source_divergent_with_gradient(processes, transformed.values)
        result = _pullback_gradient(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
    return ScalarSample(values, gradients)


def _sample_transform_with_gradient(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_jacobian(block)
        source = _sample_source_transform_with_gradient(processes, transformed.values)
        result = _pullback_gradient(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
    return ScalarSample(values, gradients)


def _sample_shear_with_gradient(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_jacobian(block)
        source = _sample_source_shear_with_gradient(processes, transformed.values)
        result = _pullback_gradient(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
    return ScalarSample(values, gradients)


def _aligned_detail_with_hessian(
    processes: _GeologyProcesses, points: np.ndarray, indices: np.ndarray
) -> ScalarHessianSample | None:
    if processes.ridge_detail is None:
        return None
    sample = processes.ridge_detail.sample_with_hessian(points)
    return ScalarHessianSample(
        sample.values[indices], sample.gradients[indices], sample.hessians[indices]
    )


def _pair_reliefs_with_hessian(
    processes: _GeologyProcesses,
    points: np.ndarray,
    prepared: PreparedGeologyHessianInputs,
) -> tuple[
    ScalarHessianSample,
    ScalarHessianSample,
    ScalarHessianSample,
    ScalarHessianSample,
    ScalarHessianSample,
]:
    detail = _aligned_detail_with_hessian(
        processes, points, prepared.motion.query_indices
    )
    detail_config = (
        None if processes.ridge_detail is None else processes.ridge_detail.config
    )
    convergent = convergent_relief_with_hessian(
        prepared.context,
        config=processes.config.convergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    divergent = divergent_relief_with_hessian(
        prepared.context,
        config=processes.config.divergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    transform, shear = fault_reliefs_with_hessian(
        prepared.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=detail_config,
    )
    total = sum_scalar_hessian_samples(
        (convergent, divergent, transform, shear), len(prepared.motion.query_indices)
    )
    return convergent, divergent, transform, shear, total


def _sample_source_tectonic_total_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ScalarHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_hessian(0)
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.query_indices
    local = (
        sum_indexed_scalar_hessian_samples(
            indices,
            _pair_reliefs_with_hessian(processes, points, inputs)[4],
            len(points),
        )
        if len(indices)
        else _zero_hessian(len(points))
    )
    return _add_regional_hessian(processes, points, local)


def _add_regional_hessian(processes, points, local):
    regional = processes.regional.sample_source_hessian(points)
    return sum_scalar_hessian_samples((local, regional), len(points))


def _sample_source_convergent_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ScalarHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_hessian(0)
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_hessian(len(points))
    detail = _aligned_detail_with_hessian(processes, points, indices)
    pairs = convergent_relief_with_hessian(
        inputs.context,
        config=processes.config.convergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_hessian_samples(indices, pairs, len(points))


def _sample_source_divergent_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ScalarHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_hessian(0)
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_hessian(len(points))
    detail = _aligned_detail_with_hessian(processes, points, indices)
    pairs = divergent_relief_with_hessian(
        inputs.context,
        config=processes.config.divergence,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_hessian_samples(indices, pairs, len(points))


def _sample_source_transform_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ScalarHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_hessian(0)
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_hessian(len(points))
    detail = _aligned_detail_with_hessian(processes, points, indices)
    pairs = transform_boundary_relief_with_hessian(
        inputs.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_hessian_samples(indices, pairs, len(points))


def _sample_source_shear_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ScalarHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_hessian(0)
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        return _zero_hessian(len(points))
    detail = _aligned_detail_with_hessian(processes, points, indices)
    pairs = shear_boundary_relief_with_hessian(
        inputs.context,
        config=processes.config.fault,
        response_scale=processes.config.motion_response_scale,
        ridge_weights=detail,
        detail_config=None
        if processes.ridge_detail is None
        else processes.ridge_detail.config,
    )
    return sum_indexed_scalar_hessian_samples(indices, pairs, len(points))


def _sample_source_total_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ScalarHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        return _zero_hessian(0)
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    tectonic = _sample_source_tectonic_total_with_hessian(
        processes, points, prepared=inputs
    )
    coastal = processes.coastal.sample_from_weight_with_hessian(
        points,
        ScalarHessianSample(
            inputs.material.continental_weight,
            inputs.material_gradients,
            inputs.material_hessians,
        ),
    )
    return ScalarHessianSample(
        coastal.values + tectonic.values,
        coastal.gradients + tectonic.gradients,
        coastal.hessians + tectonic.hessians,
    )


def _sample_source_components_with_hessian(
    processes: _GeologyProcesses,
    source_positions: np.ndarray,
    *,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> SourceReliefHessianSample:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        empty = _zero_hessian(0)
        return SourceReliefHessianSample(
            empty, empty, empty, empty, empty, empty, empty
        )
    inputs = (
        _prepare_inputs_with_hessian(processes.sources, points)
        if prepared is None
        else prepared
    )
    indices = inputs.motion.query_indices
    if len(indices) == 0:
        convergent = divergent = transform = shear = tectonic = _zero_hessian(
            len(points)
        )
    else:
        pairs = _pair_reliefs_with_hessian(processes, points, inputs)
        convergent, divergent, transform, shear, tectonic = (
            sum_indexed_scalar_hessian_samples(indices, pair, len(points))
            for pair in pairs
        )
    tectonic = _add_regional_hessian(processes, points, tectonic)
    coastal = processes.coastal.sample_from_weight_with_hessian(
        points,
        ScalarHessianSample(
            inputs.material.continental_weight,
            inputs.material_gradients,
            inputs.material_hessians,
        ),
    )
    total = ScalarHessianSample(
        coastal.values + tectonic.values,
        coastal.gradients + tectonic.gradients,
        coastal.hessians + tectonic.hessians,
    )
    return SourceReliefHessianSample(
        coastal, convergent, divergent, transform, shear, tectonic, total
    )


def _sample_elevation_components_with_hessian(
    processes: _GeologyProcesses,
    positions: np.ndarray,
    *,
    source_transform: VectorHessianSample | None = None,
    prepared: PreparedGeologyHessianInputs | None = None,
) -> ElevationHessianResult:
    points = np.asarray(positions, dtype=np.float64)
    if len(points) == 0:
        empty = _zero_hessian(0)
        return ElevationHessianResult(
            empty, empty, empty, empty, empty, empty, empty, empty, empty, empty, empty
        )
    transformed = (
        processes.sources.warp.sample_with_hessian(points)
        if source_transform is None
        else source_transform
    )
    source_points = transformed.values
    source = _sample_source_components_with_hessian(
        processes, source_points, prepared=prepared
    )
    volcanic = processes.volcanism.sample_with_hessian(points)
    impact = processes.impact.sample_with_hessian(points)
    variation = processes.variation.sample_with_hessian(points)
    coastal_elevation = _pullback_hessian(source.coastal_elevation, transformed)
    convergent_relief = _pullback_hessian(source.convergent_relief, transformed)
    divergent_relief = _pullback_hessian(source.divergent_relief, transformed)
    transform_relief = _pullback_hessian(source.transform_relief, transformed)
    shear_relief = _pullback_hessian(source.shear_relief, transformed)
    tectonic_relief = _pullback_hessian(source.tectonic_relief, transformed)
    total = _pullback_hessian(source.total, transformed)
    elevation = sum_scalar_hessian_samples(
        (total, volcanic.relief, impact, variation), len(points)
    )
    return ElevationHessianResult(
        coastal_elevation=coastal_elevation,
        volcanic_strength=volcanic.strength,
        volcanic_relief=volcanic.relief,
        convergent_relief=convergent_relief,
        divergent_relief=divergent_relief,
        transform_relief=transform_relief,
        shear_relief=shear_relief,
        tectonic_relief=tectonic_relief,
        impact_relief=impact,
        terrain_variation=variation,
        elevation=elevation,
    )


def _sample_elevation_with_hessian(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarHessianSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    hessians = np.empty((len(points), 3, 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_hessian(block)
        source = _sample_source_total_with_hessian(processes, transformed.values)
        result = _pullback_hessian(source, transformed)
        result = sum_scalar_hessian_samples(
            (
                result,
                processes.volcanism.sample_with_hessian(block).relief,
                processes.impact.sample_with_hessian(block),
                processes.variation.sample_with_hessian(block),
            ),
            len(block),
        )
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
        hessians[start:stop] = result.hessians
    return ScalarHessianSample(values, gradients, hessians)


def _sample_tectonic_total_with_hessian(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarHessianSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    hessians = np.empty((len(points), 3, 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_hessian(block)
        source = _sample_source_tectonic_total_with_hessian(
            processes, transformed.values
        )
        result = _pullback_hessian(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
        hessians[start:stop] = result.hessians
    return ScalarHessianSample(values, gradients, hessians)


def _sample_convergent_with_hessian(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarHessianSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    hessians = np.empty((len(points), 3, 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_hessian(block)
        source = _sample_source_convergent_with_hessian(processes, transformed.values)
        result = _pullback_hessian(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
        hessians[start:stop] = result.hessians
    return ScalarHessianSample(values, gradients, hessians)


def _sample_divergent_with_hessian(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarHessianSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    hessians = np.empty((len(points), 3, 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_hessian(block)
        source = _sample_source_divergent_with_hessian(processes, transformed.values)
        result = _pullback_hessian(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
        hessians[start:stop] = result.hessians
    return ScalarHessianSample(values, gradients, hessians)


def _sample_transform_with_hessian(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarHessianSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    hessians = np.empty((len(points), 3, 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_hessian(block)
        source = _sample_source_transform_with_hessian(processes, transformed.values)
        result = _pullback_hessian(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
        hessians[start:stop] = result.hessians
    return ScalarHessianSample(values, gradients, hessians)


def _sample_shear_with_hessian(
    processes: _GeologyProcesses, positions: np.ndarray
) -> ScalarHessianSample:
    points = np.asarray(positions, dtype=np.float64)
    values = np.empty(len(points), dtype=np.float64)
    gradients = np.empty((len(points), 3), dtype=np.float64)
    hessians = np.empty((len(points), 3, 3), dtype=np.float64)
    for start in range(0, len(points), 1024):
        stop = min(start + 1024, len(points))
        block = points[start:stop]
        transformed = processes.sources.warp.sample_with_hessian(block)
        source = _sample_source_shear_with_hessian(processes, transformed.values)
        result = _pullback_hessian(source, transformed)
        values[start:stop] = result.values
        gradients[start:stop] = result.gradients
        hessians[start:stop] = result.hessians
    return ScalarHessianSample(values, gradients, hessians)
