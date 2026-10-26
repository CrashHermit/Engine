"""Public geological fields and their shared continuous query composition."""

from dataclasses import dataclass, field, fields

import numpy as np

from src.worldgen.field.compose import (
    InverseCoordinateField,
    PushforwardVectorField,
    ReparameterizedVectorField,
    WarpedScalarField,
)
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
from src.worldgen.field.interaction import (
    BoundaryInteractionField,
    ConvergenceField,
    DivergenceField,
    ShearField,
)
from src.worldgen.field.motion import RegionRotationField
from src.worldgen.field.protocols import InvertibleCoordinateField
from src.worldgen.field.regions import WarpedVoronoiField
from src.worldgen.geology.config import GeologyConfig
from src.worldgen.geology.coast import CoastalField
from src.worldgen.geology.crust import WorldCrustField
from src.worldgen.geology.material import ContinentalWeightField, WorldMaterialField
from src.worldgen.geology.density import CrustDensityField
from src.worldgen.geology.erodibility import ErodibilityField
from src.worldgen.geology.inputs import (
    GeologySourceRefs,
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
    GeologySample,
    GeologyBoundaryVectorSample,
    SourceReliefSample,
    SourceReliefGradientSample,
    SourceReliefHessianSample,
    ElevationResult,
    ElevationGradientResult,
    ElevationHessianResult,
)
from src.worldgen.geology.ridge_detail import RidgeDetailField
from src.worldgen.geology.volcanism import VolcanicField, VolcanicReliefField
from src.worldgen.geology.impact import ImpactField
from src.worldgen.geology.variation import TerrainVariationField
from src.worldgen.geometry.differential import (
    pullback_covectors,
    pullback_scalar_hessians,
)


@dataclass(frozen=True, slots=True)
class _GeologyProcesses:
    """One immutable construction graph shared by the domain and its scalar views."""

    sources: GeologySourceRefs
    interaction: BoundaryInteractionField
    coastal: CoastalField
    ridge_detail: RidgeDetailField | None
    volcanism: VolcanicField
    impact: ImpactField
    variation: TerrainVariationField
    density: CrustDensityField
    erodibility: ErodibilityField
    rotations: RegionRotationField
    config: GeologyConfig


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
    if len(indices) == 0:
        return _zero_values(len(points))
    pairs = _pair_reliefs(processes, points, inputs)[4]
    return sum_indexed_scalar_values(indices, pairs, len(points))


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
    if len(indices) == 0:
        return _zero_gradient(len(points))
    pairs = _pair_reliefs_with_gradient(processes, points, inputs)[4]
    return sum_indexed_scalar_samples(indices, pairs, len(points))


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
    if len(indices) == 0:
        return _zero_hessian(len(points))
    pairs = _pair_reliefs_with_hessian(processes, points, inputs)[4]
    return sum_indexed_scalar_hessian_samples(indices, pairs, len(points))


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


@dataclass(frozen=True, slots=True)
class ElevationField:
    """World-coordinate scalar view of the shared geology composition."""

    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _sample_elevation(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _sample_elevation_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _sample_elevation_with_hessian(self.processes, positions)

    def sample_components(self, positions: np.ndarray) -> ElevationResult:
        return _sample_elevation_components(self.processes, positions)

    def sample_components_with_gradient(
        self, positions: np.ndarray
    ) -> ElevationGradientResult:
        return _sample_elevation_components_with_gradient(self.processes, positions)

    def sample_components_with_hessian(
        self, positions: np.ndarray
    ) -> ElevationHessianResult:
        return _sample_elevation_components_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class ConvergentReliefField:
    """World-coordinate scalar view of the shared geology composition."""

    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _sample_convergent(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _sample_convergent_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _sample_convergent_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class DivergentReliefField:
    """World-coordinate scalar view of the shared geology composition."""

    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _sample_divergent(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _sample_divergent_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _sample_divergent_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class TransformReliefField:
    """World-coordinate scalar view of the shared geology composition."""

    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _sample_transform(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _sample_transform_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _sample_transform_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class ShearReliefField:
    """World-coordinate scalar view of the shared geology composition."""

    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _sample_shear(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _sample_shear_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _sample_shear_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class TectonicTotalField:
    """World-coordinate scalar view of the shared geology composition."""

    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _sample_tectonic_total(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _sample_tectonic_total_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _sample_tectonic_total_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class GeologyField:
    """Configured independent geological fields and explicit grouped value sampling.

    Ordinary queries use world Cartesian coordinates. Source processes remain
    private; material-only and interaction-only queries never evaluate relief.
    """

    _processes: _GeologyProcesses
    plate_regions: WarpedVoronoiField = field(init=False)
    crust_regions: WarpedVoronoiField = field(init=False)
    crust: WorldCrustField = field(init=False)
    material: WorldMaterialField = field(init=False)
    continental_weight: WarpedScalarField = field(init=False)
    density: WarpedScalarField = field(init=False)
    erodibility: WarpedScalarField = field(init=False)
    convergence: WarpedScalarField = field(init=False)
    divergence: WarpedScalarField = field(init=False)
    shear: WarpedScalarField = field(init=False)
    coastal_elevation: WarpedScalarField = field(init=False)
    region_velocity: ReparameterizedVectorField = field(init=False)
    subduction_preference: ReparameterizedVectorField = field(init=False)
    volcanism: VolcanicField = field(init=False)
    volcanic_relief: VolcanicReliefField = field(init=False)
    impact_relief: ImpactField = field(init=False)
    terrain_variation: TerrainVariationField = field(init=False)
    convergent_relief: ConvergentReliefField = field(init=False)
    divergent_relief: DivergentReliefField = field(init=False)
    transform_relief: TransformReliefField = field(init=False)
    shear_relief: ShearReliefField = field(init=False)
    tectonic_relief: TectonicTotalField = field(init=False)
    elevation: ElevationField = field(init=False)

    def __post_init__(self) -> None:
        processes = self._processes
        refs = processes.sources
        warp = refs.warp
        object.__setattr__(
            self,
            "plate_regions",
            WarpedVoronoiField(warp, refs.plate_influence.partition),
        )
        object.__setattr__(
            self,
            "crust_regions",
            WarpedVoronoiField(warp, refs.material.crust.partition),
        )
        object.__setattr__(self, "crust", WorldCrustField(refs.material.crust, warp))
        object.__setattr__(self, "material", WorldMaterialField(refs.material, warp))
        for name, source in (
            ("continental_weight", ContinentalWeightField(refs.material)),
            ("density", processes.density),
            ("erodibility", processes.erodibility),
            ("coastal_elevation", processes.coastal),
            ("convergence", ConvergenceField(processes.interaction)),
            ("divergence", DivergenceField(processes.interaction)),
            ("shear", ShearField(processes.interaction)),
        ):
            object.__setattr__(self, name, WarpedScalarField(source, warp))
        object.__setattr__(
            self,
            "region_velocity",
            ReparameterizedVectorField(
                warp,
                PushforwardVectorField(
                    InverseCoordinateField(warp), processes.rotations
                ),
            ),
        )
        object.__setattr__(
            self,
            "subduction_preference",
            ReparameterizedVectorField(
                warp,
                PushforwardVectorField(InverseCoordinateField(warp), refs.preference),
            ),
        )
        object.__setattr__(self, "volcanism", processes.volcanism)
        object.__setattr__(
            self, "volcanic_relief", VolcanicReliefField(processes.volcanism)
        )
        object.__setattr__(self, "impact_relief", processes.impact)
        object.__setattr__(self, "terrain_variation", processes.variation)
        object.__setattr__(self, "convergent_relief", ConvergentReliefField(processes))
        object.__setattr__(self, "divergent_relief", DivergentReliefField(processes))
        object.__setattr__(self, "transform_relief", TransformReliefField(processes))
        object.__setattr__(self, "shear_relief", ShearReliefField(processes))
        object.__setattr__(self, "tectonic_relief", TectonicTotalField(processes))
        object.__setattr__(self, "elevation", ElevationField(processes))

    @property
    def config(self) -> GeologyConfig:
        return self._processes.config

    @property
    def warp(self) -> InvertibleCoordinateField:
        return self._processes.sources.warp

    def sample(self, positions: np.ndarray) -> GeologySample:
        """Evaluate all named values, sharing preparation once per bounded block."""
        points = np.asarray(positions, dtype=np.float64)
        arrays = {
            item.name: np.empty(
                len(points),
                dtype=(
                    np.int64
                    if item.name in ("plate_ids", "crust_region_ids")
                    else np.bool_
                    if item.name == "continental_mask"
                    else np.float64
                ),
            )
            for item in fields(GeologySample)
        }
        processes = self._processes
        for start in range(0, len(points), 1024):
            stop = min(start + 1024, len(points))
            block = points[start:stop]
            source_positions = self.warp.sample(block)
            prepared = _prepare_inputs(processes.sources, source_positions)
            elevation = _sample_elevation_components(
                processes, block, source_positions=source_positions, prepared=prepared
            )
            interaction = processes.interaction.sample_from_motion(
                len(block), prepared.motion
            )
            crust_ids = prepared.crust_regions.voronoi.owner_seed_id
            diagnostics = {
                "plate_ids": prepared.plate_regions.voronoi.owner_seed_id,
                "crust_region_ids": crust_ids,
                "continental_mask": processes.sources.material.crust.continental_regions[
                    crust_ids
                ],
                "continental_weight": prepared.material.continental_weight,
                "subduction_preference_strength": np.linalg.norm(
                    prepared.preference_vectors, axis=1
                ),
                "max_plate_weight": np.max(prepared.plate_regions.weights, axis=1),
                "region_overlap": np.bincount(
                    prepared.motion.query_indices,
                    weights=prepared.motion.influence,
                    minlength=len(block),
                ).astype(np.float64, copy=False),
                "convergence": interaction.convergence,
                "divergence": interaction.divergence,
                "shear": interaction.shear,
            }
            for name, values in diagnostics.items():
                arrays[name][start:stop] = values
            for item in fields(elevation):
                arrays[item.name][start:stop] = getattr(elevation, item.name)
        return GeologySample(**arrays)

    def sample_boundary_vectors(
        self, positions: np.ndarray
    ) -> GeologyBoundaryVectorSample:
        """Inspect the same labeled transported pairs used by response evaluation."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            indices = np.empty(0, dtype=np.int64)
            pairs = np.empty((0, 2), dtype=np.int64)
            values = np.empty(0, dtype=np.float64)
            normals = np.empty((0, 3), dtype=np.float64)
            vectors = np.empty((0, 2, 3), dtype=np.float64)
            for array in (indices, pairs, values, normals, vectors):
                array.setflags(write=False)
            return GeologyBoundaryVectorSample(
                indices, pairs, values, values, normals, vectors
            )
        source = self.warp.sample(query)
        transported = self._processes.sources.motion.vectors.sample(source)
        return GeologyBoundaryVectorSample(
            transported.query_indices,
            transported.region_pairs,
            transported.influence,
            transported.plane_distance,
            transported.normals,
            transported.vectors,
        )
