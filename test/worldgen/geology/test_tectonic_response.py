from dataclasses import replace

import numpy as np
from numba import get_num_threads, set_num_threads
from scipy.spatial import Voronoi

from src.worldgen.config import WorldgenConfig
from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.generate import generate_world_field
from src.worldgen.geology.convergence import (
    ConvergenceConfig,
    convergent_relief,
    convergent_relief_with_gradient,
    convergent_relief_with_hessian,
)
from src.worldgen.geology.collision import CollisionConfig
from src.worldgen.geology.divergence import (
    DivergenceConfig,
    divergent_relief,
    divergent_relief_with_gradient,
    divergent_relief_with_hessian,
)
from src.worldgen.geology.fault import (
    FaultConfig,
    fault_reliefs_with_gradient,
    fault_reliefs_with_hessian,
    shear_boundary_relief,
    shear_boundary_relief_with_gradient,
    shear_boundary_relief_with_hessian,
    transform_boundary_relief,
    transform_boundary_relief_with_gradient,
    transform_boundary_relief_with_hessian,
)
from src.worldgen.geology.interaction import (
    TectonicContextGradientSample,
    TectonicContextHessianSample,
    TectonicContextSample,
)
from src.worldgen.geology.profile_config import ReliefProfileConfig
from src.worldgen.geology.ridge_detail import RidgeDetailConfig
from src.worldgen.geology.subduction import SubductionConfig


_CONTEXT_COEFFICIENTS = (
    (0.08, np.array([1.0, 0.1, -0.2]), np.diag([0.15, 0.03, 0.05])),
    (0.58, np.array([0.02, 0.0, 0.1]), np.diag([0.02, 0.01, 0.04])),
    (0.42, np.array([0.06, -0.02, 0.0]), np.diag([0.02, 0.01, 0.01])),
    (7.5, np.array([0.2, 0.4, 0.0]), np.diag([0.08, 0.03, 0.0])),
    (5.2, np.array([-0.3, 0.0, 0.2]), np.diag([0.02, 0.01, 0.03])),
    (8.0, np.array([0.1, 0.0, -0.4]), np.diag([0.03, 0.0, 0.05])),
    (0.73, np.array([0.05, -0.03, 0.02]), np.diag([0.02, 0.01, 0.015])),
)
_DETAIL_COEFFICIENTS = (
    0.51,
    np.array([0.13, -0.07, 0.11]),
    np.diag([0.04, 0.02, 0.03]),
)


def _polynomial_records(points, coefficients):
    values, gradients, hessians = [], [], []
    for intercept, linear, curvature in coefficients:
        values.append(
            intercept
            + points @ linear
            + 0.5 * np.einsum("ni,ij,nj->n", points, curvature, points)
        )
        gradients.append(linear + points @ curvature)
        hessians.append(np.broadcast_to(curvature, (len(points), 3, 3)))
    return (
        np.column_stack(values),
        np.stack(gradients, axis=1),
        np.stack(hessians, axis=1),
    )


def _context(points, order):
    values, gradients, hessians = _polynomial_records(points, _CONTEXT_COEFFICIENTS)
    sample = TectonicContextSample(*(values[:, index] for index in range(7)))
    if order == 0:
        return sample
    gradient = TectonicContextGradientSample(
        sample, *(gradients[:, index] for index in range(7))
    )
    if order == 1:
        return gradient
    return TectonicContextHessianSample(
        *(
            ScalarHessianSample(
                values[:, index], gradients[:, index], hessians[:, index]
            )
            for index in range(7)
        )
    )


def _detail(points, order, mode):
    if mode == "absent":
        return None
    values, gradients, hessians = _polynomial_records(points, (_DETAIL_COEFFICIENTS,))
    if order == 0:
        return values[:, 0]
    if order == 1:
        return ScalarSample(values[:, 0], gradients[:, 0])
    return ScalarHessianSample(values[:, 0], gradients[:, 0], hessians[:, 0])


def _configs(mode):
    collision = replace(
        ConvergenceConfig().collision,
        profile=ReliefProfileConfig(width_percent=40.0, height_percent=170.0),
        crest_width_fraction=0.3,
    )
    subduction = replace(
        ConvergenceConfig().subduction,
        profile=ReliefProfileConfig(width_percent=30.0, height_percent=90.0),
        arc_height_multiplier=1.5,
        trench_depth_multiplier=0.7,
    )
    convergence = ConvergenceConfig(collision=collision, subduction=subduction)
    divergence = DivergenceConfig(
        rift=ReliefProfileConfig(width_percent=45.0, height_percent=120.0),
        ridge=ReliefProfileConfig(width_percent=25.0, height_percent=70.0),
        ridge_axial_width_fraction=0.16,
    )
    fault = FaultConfig(
        transform=ReliefProfileConfig(width_percent=100.0, height_percent=100.0),
        shear=ReliefProfileConfig(width_percent=100.0, height_percent=80.0),
        motion_smoothing_width=0.3,
    )
    detail = RidgeDetailConfig()
    if mode == "disabled":
        detail = replace(
            detail,
            blend=0.0,
            arc_strength=0.0,
            ridge_strength=0.0,
            rift_strength=0.0,
            transform_strength=0.0,
            shear_strength=0.0,
        )
    return convergence, divergence, fault, detail


def _evaluate(family, points, order, mode="enabled"):
    convergence_config, divergence_config, fault_config, detail_config = _configs(mode)
    context = _context(points, order)
    ridge_weights = _detail(points, order, mode)
    common = dict(
        response_scale=2.0,
        ridge_weights=ridge_weights,
        detail_config=None if mode == "absent" else detail_config,
    )
    if family == "convergent":
        return (
            convergent_relief(context, config=convergence_config, **common)
            if order == 0
            else convergent_relief_with_gradient(
                context, config=convergence_config, **common
            )
            if order == 1
            else convergent_relief_with_hessian(
                context, config=convergence_config, **common
            )
        )
    if family == "divergent":
        return (
            divergent_relief(context, config=divergence_config, **common)
            if order == 0
            else divergent_relief_with_gradient(
                context, config=divergence_config, **common
            )
            if order == 1
            else divergent_relief_with_hessian(
                context, config=divergence_config, **common
            )
        )
    function = {
        ("transform", 0): transform_boundary_relief,
        ("transform", 1): transform_boundary_relief_with_gradient,
        ("transform", 2): transform_boundary_relief_with_hessian,
        ("shear", 0): shear_boundary_relief,
        ("shear", 1): shear_boundary_relief_with_gradient,
        ("shear", 2): shear_boundary_relief_with_hessian,
    }[(family, order)]
    return function(context, config=fault_config, **common)


def _values(result):
    return result if isinstance(result, np.ndarray) else result.values


def _gradients(result):
    return result.gradients


def test_convergent_process_preserves_ordered_collision_subduction_blend_and_scaling():
    points = np.array(
        [
            [-0.3, 0.1, 0.0],
            [-0.08, -0.2, 0.1],
            [0.0, 0.0, 0.0],
            [0.04, 0.2, -0.1],
            [0.25, 0.0, 0.2],
        ]
    )
    config = _configs("enabled")[0]
    context = _context(points, 0)
    actual = convergent_relief(
        context,
        config=config,
        response_scale=2.0,
        ridge_weights=_detail(points, 0, "enabled"),
        detail_config=RidgeDetailConfig(),
    )
    reversed_context = TectonicContextSample(
        -context.plane_distance,
        context.continental_blend,
        1.0 - context.b_overrides_weight,
        context.convergence,
        context.divergence,
        context.shear,
        context.influence,
    )
    reversed_sides = convergent_relief(
        reversed_context,
        config=config,
        response_scale=2.0,
        ridge_weights=_detail(points, 0, "enabled"),
        detail_config=RidgeDetailConfig(),
    )
    np.testing.assert_allclose(reversed_sides, actual, atol=1e-14)
    scaled = convergent_relief(
        context,
        config=config,
        response_scale=4.0,
        ridge_weights=_detail(points, 0, "enabled"),
        detail_config=RidgeDetailConfig(),
    )
    assert not np.array_equal(actual, scaled)


def test_trench_depth_configuration_propagates_without_scaling_overriding_arc():
    context = TectonicContextSample(
        plane_distance=np.array([0.0, 0.25]),
        continental_blend=np.zeros(2),
        b_overrides_weight=np.ones(2),
        convergence=np.ones(2),
        divergence=np.zeros(2),
        shear=np.zeros(2),
        influence=np.ones(2),
    )
    collision = CollisionConfig(
        profile=ReliefProfileConfig(width_percent=100.0, height_percent=0.0)
    )
    profile = ReliefProfileConfig(width_percent=100.0, height_percent=100.0)
    full_depth_config = ConvergenceConfig(
        collision=collision,
        subduction=SubductionConfig(
            profile=profile,
            arc_height_multiplier=1.5,
            trench_depth_multiplier=1.0,
        ),
    )
    half_depth_config = ConvergenceConfig(
        collision=collision,
        subduction=SubductionConfig(
            profile=profile,
            arc_height_multiplier=1.5,
            trench_depth_multiplier=0.5,
        ),
    )
    full_depth = convergent_relief(
        context, config=full_depth_config, response_scale=1.0
    )
    half_depth = convergent_relief(
        context, config=half_depth_config, response_scale=1.0
    )

    assert half_depth[0] == full_depth[0] * 0.5
    assert half_depth[1] == full_depth[1] > 0.0


def test_divergent_process_applies_material_blend_overlap_and_zero_motion_gates():
    points = np.random.default_rng(41).uniform(-0.3, 0.3, size=(17, 3))
    context = _context(points, 0)
    config = _configs("enabled")[1]
    actual = divergent_relief(context, config=config, response_scale=2.0)
    zero_influence = TectonicContextSample(
        context.plane_distance,
        context.continental_blend,
        context.b_overrides_weight,
        context.convergence,
        context.divergence,
        context.shear,
        np.zeros(len(points)),
    )
    zero_motion = TectonicContextSample(
        context.plane_distance,
        context.continental_blend,
        context.b_overrides_weight,
        context.convergence,
        np.zeros(len(points)),
        context.shear,
        context.influence,
    )
    np.testing.assert_array_equal(
        divergent_relief(zero_influence, config=config, response_scale=2.0),
        np.zeros(len(points)),
    )
    np.testing.assert_array_equal(
        divergent_relief(zero_motion, config=config, response_scale=2.0),
        np.zeros(len(points)),
    )
    assert np.any(actual != 0.0)


def test_fault_processes_preserve_sign_shear_budget_saturation_and_support():
    context = TectonicContextSample(
        np.zeros(4),
        np.ones(4),
        np.full(4, 0.5),
        np.array([0.0, 2.0, 2.0, 0.0]),
        np.zeros(4),
        np.array([2.0, 2.0, 2.0, 0.0]),
        np.ones(4),
    )
    fault = FaultConfig(
        transform=ReliefProfileConfig(width_percent=100.0, height_percent=100.0),
        shear=ReliefProfileConfig(width_percent=100.0, height_percent=100.0),
        motion_smoothing_width=0.01,
    )
    transform = transform_boundary_relief(context, config=fault, response_scale=0.5)
    shear = shear_boundary_relief(context, config=fault, response_scale=0.5)
    np.testing.assert_array_equal(np.sign(transform), [0.0, 1.0, 1.0, 0.0])
    assert shear[0] > 0.0 and shear[-1] == 0.0
    assert np.all(shear >= 0.0)
    assert np.all(np.abs(transform) < 1.0)
    reversed_context = TectonicContextSample(
        context.plane_distance,
        context.continental_blend,
        context.b_overrides_weight,
        context.divergence,
        context.convergence,
        context.shear,
        context.influence,
    )
    np.testing.assert_allclose(
        transform_boundary_relief(reversed_context, config=fault, response_scale=0.5),
        -transform,
    )
    np.testing.assert_allclose(
        shear_boundary_relief(reversed_context, config=fault, response_scale=0.5),
        shear,
    )
    beyond = TectonicContextSample(
        np.array([0.0, 1.0, 1.5]),
        np.ones(3),
        np.full(3, 0.5),
        np.ones(3),
        np.zeros(3),
        np.ones(3),
        np.ones(3),
    )
    assert transform_boundary_relief(beyond, config=fault, response_scale=0.5)[0] != 0.0
    np.testing.assert_array_equal(
        transform_boundary_relief(beyond, config=fault, response_scale=0.5)[1:],
        [0.0, 0.0],
    )


def test_profile_families_retain_product_rules_and_saturation_chain_derivatives():
    points = np.array([[0.04, 0.1, -0.2], [-0.06, -0.2, 0.3]])
    epsilon = 1e-6
    for mode in ("absent", "enabled", "disabled"):
        for family in ("convergent", "divergent", "transform", "shear"):
            analytic = _evaluate(family, points, 1, mode)
            numerical = np.column_stack(
                [
                    (
                        _values(_evaluate(family, points + epsilon * axis, 0, mode))
                        - _values(_evaluate(family, points - epsilon * axis, 0, mode))
                    )
                    / (2.0 * epsilon)
                    for axis in np.eye(3)
                ]
            )
            np.testing.assert_allclose(
                analytic.gradients, numerical, rtol=1e-6, atol=1e-9
            )


def test_profile_family_hessians_compose_motion_material_polarity_and_detail():
    points = np.array([[0.04, 0.1, -0.2], [-0.06, -0.2, 0.3]])
    epsilon = 1e-5
    for family in ("convergent", "divergent", "transform", "shear"):
        hessian = _evaluate(family, points, 2, "enabled")
        gradient = _evaluate(family, points, 1, "enabled")
        np.testing.assert_allclose(
            hessian.values, gradient.values, rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            hessian.gradients, gradient.gradients, rtol=1e-11, atol=1e-12
        )
        numerical = np.stack(
            [
                (
                    _evaluate(family, points + epsilon * axis, 1, "enabled").gradients
                    - _evaluate(family, points - epsilon * axis, 1, "enabled").gradients
                )
                / (2.0 * epsilon)
                for axis in np.eye(3)
            ],
            axis=-1,
        )
        np.testing.assert_allclose(hessian.hessians, numerical, rtol=2e-3, atol=2e-5)
        np.testing.assert_allclose(
            hessian.hessians, hessian.hessians.swapaxes(1, 2), rtol=0.0, atol=2e-10
        )


def test_grouped_fault_derivatives_equal_selective_families_and_pair_order():
    points = np.random.default_rng(7314).uniform(-0.25, 0.25, (2062, 3))
    contexts = _context(points, 1)
    detail = _detail(points, 1, "enabled")
    config = _configs("enabled")[2]
    transform, shear = fault_reliefs_with_gradient(
        contexts,
        config=config,
        response_scale=2.0,
        ridge_weights=detail,
        detail_config=RidgeDetailConfig(),
    )
    np.testing.assert_array_equal(
        transform.values,
        transform_boundary_relief(
            _context(points, 0),
            config=config,
            response_scale=2.0,
            ridge_weights=_detail(points, 0, "enabled"),
            detail_config=RidgeDetailConfig(),
        ),
    )
    np.testing.assert_array_equal(
        shear.values,
        shear_boundary_relief(
            _context(points, 0),
            config=config,
            response_scale=2.0,
            ridge_weights=_detail(points, 0, "enabled"),
            detail_config=RidgeDetailConfig(),
        ),
    )
    selective_transform = transform_boundary_relief_with_gradient(
        contexts,
        config=config,
        response_scale=2.0,
        ridge_weights=detail,
        detail_config=RidgeDetailConfig(),
    )
    selective_shear = shear_boundary_relief_with_gradient(
        contexts,
        config=config,
        response_scale=2.0,
        ridge_weights=detail,
        detail_config=RidgeDetailConfig(),
    )
    np.testing.assert_array_equal(transform.gradients, selective_transform.gradients)
    np.testing.assert_array_equal(shear.gradients, selective_shear.gradients)

    hessian_context = _context(points, 2)
    hessian_detail = _detail(points, 2, "enabled")
    transform_hessian, shear_hessian = fault_reliefs_with_hessian(
        hessian_context,
        config=config,
        response_scale=2.0,
        ridge_weights=hessian_detail,
        detail_config=RidgeDetailConfig(),
    )
    assert (
        transform_hessian.hessians.shape
        == shear_hessian.hessians.shape
        == (len(points), 3, 3)
    )
    for array in (
        transform.values,
        transform.gradients,
        shear.values,
        shear.gradients,
        transform_hessian.hessians,
        shear_hessian.hessians,
    ):
        assert not array.flags.writeable


def test_public_geology_preserves_junction_pairs_and_grouped_contributions():
    geology = generate_world_field(WorldgenConfig(seed=2026)).geology
    vertices = Voronoi(geology.plate_regions.voronoi.seeds).vertices
    junction = vertices[np.argmin(np.linalg.norm(vertices, axis=1))]
    world_point = geology.warp.inverse(junction[None, :])
    diagnostic = geology.sample_boundary_vectors(world_point)
    assert len(diagnostic.region_pairs) >= 3
    grouped = geology.sample(world_point)
    for name in (
        "convergent_relief",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
    ):
        np.testing.assert_array_equal(
            getattr(geology, name).sample(world_point), getattr(grouped, name)
        )
    np.testing.assert_array_equal(
        geology.elevation.sample(world_point), grouped.elevation
    )


def test_parallel_record_order_split_strides_empty_and_input_immutability():
    backing = np.random.default_rng(713).uniform(-0.25, 0.25, (2206, 3))
    points = backing[::2]
    points.setflags(write=False)
    original = points.copy()
    original_threads = get_num_threads()
    families = ("convergent", "divergent", "transform", "shear")
    modes = ("absent", "enabled", "disabled")

    def records(result, order):
        if order == 0:
            return (result,)
        return (result.values, result.gradients) + (
            (result.hessians,) if order == 2 else ()
        )

    try:
        expected = {
            (family, order, mode): _evaluate(family, points, order, mode)
            for family in families
            for order in (0, 1, 2)
            for mode in modes
        }
        parts = {
            (family, order, mode): [
                _evaluate(family, points[start : start + 127], order, mode)
                for start in range(0, len(points), 127)
            ]
            for family in families
            for order in (0, 1, 2)
            for mode in modes
        }
        empty_points = np.empty((0, 3), dtype=np.float64)
        for family in families:
            for order in (0, 1, 2):
                for mode in modes:
                    empty = _evaluate(family, empty_points, order, mode)
                    for array in records(empty, order):
                        assert array.shape == (
                            (0,)
                            if array.ndim == 1
                            else (0, 3)
                            if array.ndim == 2
                            else (0, 3, 3)
                        )
                        assert array.dtype == np.float64

        for thread_count in sorted({1, min(4, original_threads)}):
            set_num_threads(thread_count)
            for key, result in expected.items():
                family, order, mode = key
                actual = _evaluate(family, points, order, mode)
                for actual_array, expected_array in zip(
                    records(actual, order), records(result, order), strict=True
                ):
                    np.testing.assert_array_equal(actual_array, expected_array)
                for index, expected_array in enumerate(records(result, order)):
                    joined = np.concatenate(
                        [records(part, order)[index] for part in parts[key]], axis=0
                    )
                    np.testing.assert_array_equal(joined, expected_array)
        np.testing.assert_array_equal(points, original)
    finally:
        set_num_threads(original_threads)
