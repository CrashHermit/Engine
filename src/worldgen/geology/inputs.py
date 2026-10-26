"""Shared private source-coordinate preparation for geology queries."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.voronoi import VoronoiSample
from src.worldgen.field.boundary_motion import (
    BoundaryMotionField,
    BoundaryMotionGradientSample,
    BoundaryMotionHessianSample,
    BoundaryMotionSample,
)
from src.worldgen.field.differential import (
    ScalarHessianSample,
    VectorHessianSample,
    VectorSample,
)
from src.worldgen.field.region_influence import (
    RegionInfluenceField,
    RegionInfluenceSample,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.field.protocols import InvertibleCoordinateField
from src.worldgen.geology.interaction import (
    TectonicContextField,
    TectonicContextGradientSample,
    TectonicContextHessianSample,
    TectonicContextSample,
)
from src.worldgen.geology.material import CrustInfluenceField, CrustInfluenceSample
from src.worldgen.geology.subduction_preference import SubductionPreferenceField
from src.worldgen.geometry.differential import (
    pushforward_vector_hessians,
    pushforward_vector_jacobians,
    pushforward_vectors,
)


@dataclass(frozen=True, slots=True)
class GeologySourceRefs:
    warp: InvertibleCoordinateField
    plate_influence: RegionInfluenceField
    overlap: RegionOverlapField
    motion: BoundaryMotionField
    material: CrustInfluenceField
    preference: SubductionPreferenceField
    context: TectonicContextField


@dataclass(frozen=True, slots=True)
class PreparedGeologyInputs:
    plate_regions: RegionInfluenceSample
    crust_regions: RegionInfluenceSample
    material: CrustInfluenceSample
    preference_vectors: np.ndarray
    motion: BoundaryMotionSample
    context: TectonicContextSample


@dataclass(frozen=True, slots=True)
class PreparedGeologyGradientInputs:
    plate_regions: RegionInfluenceSample
    crust_regions: RegionInfluenceSample
    material: CrustInfluenceSample
    plate_region_gradients: np.ndarray
    crust_region_gradients: np.ndarray
    material_gradients: np.ndarray
    preference: VectorSample
    motion: BoundaryMotionGradientSample
    context: TectonicContextGradientSample


@dataclass(frozen=True, slots=True)
class PreparedGeologyHessianInputs:
    plate_regions: RegionInfluenceSample
    crust_regions: RegionInfluenceSample
    material: CrustInfluenceSample
    plate_region_gradients: np.ndarray
    plate_region_hessians: np.ndarray
    crust_region_gradients: np.ndarray
    crust_region_hessians: np.ndarray
    material_gradients: np.ndarray
    material_hessians: np.ndarray
    preference: VectorHessianSample
    motion: BoundaryMotionHessianSample
    context: TectonicContextHessianSample


def _readonly_empty(shape: tuple[int, ...], dtype=np.float64) -> np.ndarray:
    value = np.empty(shape, dtype=dtype)
    value.setflags(write=False)
    return value


def _empty_scalar_hessian() -> ScalarHessianSample:
    return ScalarHessianSample(
        _readonly_empty((0,)),
        _readonly_empty((0, 3)),
        _readonly_empty((0, 3, 3)),
    )


def _empty_context() -> TectonicContextSample:
    empty = _readonly_empty((0,))
    return TectonicContextSample(empty, empty, empty, empty, empty, empty, empty)


def _empty_membership(source: RegionInfluenceField) -> RegionInfluenceSample:
    count = len(source.partition.seeds)
    return RegionInfluenceSample(
        VoronoiSample(_readonly_empty((0,), np.int64), _readonly_empty((0, count))),
        _readonly_empty((0, count)),
    )


def _empty_inputs(
    refs: GeologySourceRefs,
) -> tuple[
    RegionInfluenceSample,
    RegionInfluenceSample,
    CrustInfluenceSample,
    np.ndarray,
    BoundaryMotionSample,
    TectonicContextSample,
]:
    plate = _empty_membership(refs.plate_influence)
    crust = _empty_membership(refs.material.regions)
    material = CrustInfluenceSample(_readonly_empty((0,)))
    vectors = _readonly_empty((0, 3))
    ids = _readonly_empty((0,), np.int64)
    pairs = _readonly_empty((0, 2), np.int64)
    motion = BoundaryMotionSample(
        ids,
        pairs,
        _readonly_empty((0,)),
        _readonly_empty((0,)),
        vectors,
        *(_readonly_empty((0,)) for _ in range(4)),
    )
    return plate, crust, material, vectors, motion, _empty_context()


def _prepare_inputs(
    refs: GeologySourceRefs, source_positions: np.ndarray
) -> PreparedGeologyInputs:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        plate, crust, material, vectors, motion, context = _empty_inputs(refs)
        return PreparedGeologyInputs(plate, crust, material, vectors, motion, context)
    plate_regions = refs.plate_influence.sample(points)
    overlap = refs.overlap.sample_from_regions(plate_regions)
    transformation = refs.warp.inverse_with_jacobian(points)
    vectors = refs.motion.vectors.sample_from_overlap(
        points, overlap, transformation=transformation
    )
    motion = refs.motion.sample_from_vectors(vectors)
    crust_regions = refs.material.regions.sample(points)
    material = refs.material.sample_from_regions(crust_regions)
    preference_vectors = refs.preference.sample_from_regions(points, crust_regions)
    preference_vectors = pushforward_vectors(
        preference_vectors, transformation.jacobians
    )
    context = refs.context.sample_pairs(
        points, motion, material_sample=material, preference_vectors=preference_vectors
    )
    return PreparedGeologyInputs(
        plate_regions, crust_regions, material, preference_vectors, motion, context
    )


def _prepare_inputs_with_gradient(
    refs: GeologySourceRefs, source_positions: np.ndarray
) -> PreparedGeologyGradientInputs:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        plate, crust, material, _, motion, context = _empty_inputs(refs)
        empty_regional = _readonly_empty(
            (0, len(refs.plate_influence.partition.seeds), 3)
        )
        empty_crust = _readonly_empty((0, len(refs.material.crust.partition.seeds), 3))
        empty = _readonly_empty((0, 3))
        preference = VectorSample(empty, _readonly_empty((0, 3, 3)))
        motion_gradient = BoundaryMotionGradientSample(
            motion,
            *(_readonly_empty((0, 3)) for _ in range(6)),
            _readonly_empty((0, 3, 3)),
        )
        context_gradient = TectonicContextGradientSample(
            context, *(_readonly_empty((0, 3)) for _ in range(7))
        )
        return PreparedGeologyGradientInputs(
            plate,
            crust,
            material,
            empty_regional,
            empty_crust,
            empty,
            preference,
            motion_gradient,
            context_gradient,
        )
    plate, plate_gradients = refs.plate_influence.sample_with_gradient(points)
    overlap = refs.overlap.sample_from_regions(plate)
    transformation = refs.warp.inverse_with_hessian(points)
    vector_sample = refs.motion.vectors.sample_from_overlap_with_jacobian(
        points, overlap, transformation=transformation
    )
    motion = refs.motion.sample_from_regions_with_gradient(
        points,
        plate,
        plate_gradients,
        overlap_sample=overlap,
        vector_sample=vector_sample,
    )
    crust, crust_gradients = refs.material.regions.sample_with_gradient(points)
    material, material_gradients = refs.material.sample_from_regions_with_gradient(
        crust, crust_gradients
    )
    source_preference = refs.preference.sample_with_jacobian(
        points, crust, crust_gradients
    )
    preference_values = pushforward_vectors(
        source_preference.values, transformation.jacobians
    )
    preference_jacobians = pushforward_vector_jacobians(
        source_preference.values,
        source_preference.jacobians,
        transformation.jacobians,
        transformation.hessians,
    )
    preference = VectorSample(preference_values, preference_jacobians)
    context = refs.context.sample_pairs_with_gradient(
        points,
        motion,
        material_sample=material,
        material_gradient=material_gradients,
        preference_vectors=preference_values,
        preference_jacobian=preference_jacobians,
    )
    return PreparedGeologyGradientInputs(
        plate,
        crust,
        material,
        plate_gradients,
        crust_gradients,
        material_gradients,
        preference,
        motion,
        context,
    )


def _prepare_inputs_with_hessian(
    refs: GeologySourceRefs, source_positions: np.ndarray
) -> PreparedGeologyHessianInputs:
    points = np.asarray(source_positions, dtype=np.float64)
    if len(points) == 0:
        plate, crust, material, _, motion, context = _empty_inputs(refs)
        pcount, ccount = (
            len(refs.plate_influence.partition.seeds),
            len(refs.material.crust.partition.seeds),
        )
        pgrad, phess = (
            _readonly_empty((0, pcount, 3)),
            _readonly_empty((0, pcount, 3, 3)),
        )
        cgrad, chess = (
            _readonly_empty((0, ccount, 3)),
            _readonly_empty((0, ccount, 3, 3)),
        )
        empty, emptyh = _readonly_empty((0, 3)), _readonly_empty((0, 3, 3))
        preference = VectorHessianSample(
            empty, _readonly_empty((0, 3, 3)), _readonly_empty((0, 3, 3, 3))
        )
        scalar = _empty_scalar_hessian()
        motion_h = BoundaryMotionHessianSample(
            _readonly_empty((0,), np.int64),
            _readonly_empty((0, 2), np.int64),
            *([scalar] * 6),
            VectorHessianSample(
                empty, _readonly_empty((0, 3, 3)), _readonly_empty((0, 3, 3, 3))
            ),
        )
        context_h = TectonicContextHessianSample(*([scalar] * 7))
        return PreparedGeologyHessianInputs(
            plate,
            crust,
            material,
            pgrad,
            phess,
            cgrad,
            chess,
            empty,
            emptyh,
            preference,
            motion_h,
            context_h,
        )
    plate, plate_gradients, plate_hessians = refs.plate_influence.sample_with_hessian(
        points
    )
    overlap = refs.overlap.sample_from_regions_with_hessian(
        plate, plate_gradients, plate_hessians
    )
    transformation = refs.warp.inverse_with_third_derivatives(points)
    vectors = refs.motion.vectors.sample_from_overlap_with_hessian(
        points, overlap.sample, transformation=transformation
    )
    motion = refs.motion.sample_from_regions_with_hessian(
        points,
        plate,
        plate_gradients,
        plate_hessians,
        overlap_sample=overlap,
        vector_sample=vectors,
    )
    crust, crust_gradients, crust_hessians = refs.material.regions.sample_with_hessian(
        points
    )
    material, material_gradients, material_hessians = (
        refs.material.sample_from_regions_with_hessian(
            crust, crust_gradients, crust_hessians
        )
    )
    source_preference = refs.preference.sample_with_hessian(
        points, crust, crust_gradients, crust_hessians
    )
    preference_values = pushforward_vectors(
        source_preference.values, transformation.jacobians
    )
    preference_jacobians = pushforward_vector_jacobians(
        source_preference.values,
        source_preference.jacobians,
        transformation.jacobians,
        transformation.hessians,
    )
    preference_hessians = pushforward_vector_hessians(
        source_preference.values,
        source_preference.jacobians,
        source_preference.hessians,
        transformation.jacobians,
        transformation.hessians,
        transformation.third_derivatives,
    )
    preference = VectorHessianSample(
        preference_values, preference_jacobians, preference_hessians
    )
    context = refs.context.sample_pairs_with_hessian(
        points,
        motion,
        material_sample=material,
        material_gradient=material_gradients,
        material_hessian=material_hessians,
        preference_vectors=preference_values,
        preference_jacobian=preference_jacobians,
        preference_hessian=preference_hessians,
    )
    return PreparedGeologyHessianInputs(
        plate,
        crust,
        material,
        plate_gradients,
        plate_hessians,
        crust_gradients,
        crust_hessians,
        material_gradients,
        material_hessians,
        preference,
        motion,
        context,
    )
