from dataclasses import replace

import numpy as np


from src.worldgen.field.differential import ScalarHessianSample
from src.worldgen.field.noise import NoiseConfig
from src.worldgen.geology.collision import (
    collision_profile_with_hessian,
    collision_profile_with_partials,
    collision_response_with_gradient,
    collision_response_with_hessian,
)
from src.worldgen.geology.fault import fault_profile_with_partials
from src.worldgen.geology.ridge_detail import RidgeDetailConfig, RidgeDetailField
from src.worldgen.geology.subduction import (
    subduction_profile,
    subduction_profile_with_hessian,
    subduction_profile_with_partials,
    subduction_response,
    subduction_response_with_gradient,
    subduction_response_with_hessian,
)
from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field


def test_arc_detail_preserves_trench_and_changes_overriding_arc():
    distance = np.array([-0.1, 0.0, 0.25])
    ones = np.ones(3)
    parameters = (1.0, 1.0, 1.3, 0.7)
    base = subduction_response(
        distance, ones, ones, parameters=parameters, response_scale=1.0
    )
    varied = subduction_response(
        distance,
        ones,
        ones,
        parameters=parameters,
        response_scale=1.0,
        detail_weights=np.zeros(3),
        arc_strength=0.45,
    )
    np.testing.assert_array_equal(varied[:2], base[:2])
    assert 0 < varied[2] < base[2]


def test_divergent_detail_preserves_axes_and_varies_shoulders():
    from src.worldgen.geology.divergence import divergent_responses

    distance = np.array([0.0, 0.3])
    ones = np.ones(2)
    common = dict(
        rift_parameters=(1.0, 1.0),
        ridge_parameters=(1.0, 1.0, 0.125),
        response_scale=1.0,
    )
    plain = divergent_responses(distance, ones, **common)
    detailed = divergent_responses(
        distance,
        ones,
        **common,
        detail_weights=np.zeros(2),
        ridge_strength=0.3,
        rift_strength=0.3,
    )
    for plain_family, detailed_family in zip(plain, detailed, strict=True):
        assert detailed_family[0] == plain_family[0]
        assert detailed_family[1] != plain_family[1]
    gated = divergent_responses(
        distance,
        np.zeros(2),
        **common,
        detail_weights=np.ones(2),
        ridge_strength=0.3,
        rift_strength=0.3,
    )
    np.testing.assert_array_equal(gated, (np.zeros(2), np.zeros(2)))


def test_fault_detail_preserves_sign_and_support():
    from src.worldgen.geology.fault import transform_response, shear_response

    distance = np.array([0.0, 0.0, 0.0, 1.0])
    closing = np.array([1.0, -1.0, 0.0, 1.0])
    shear = np.ones(4)
    parameters = (1.0, 1.0, 0.15)
    for response in (transform_response, shear_response):
        base = response(
            distance,
            closing,
            shear,
            parameters=parameters,
            smoothing=0.01,
            response_scale=1.0,
        )
        varied = response(
            distance,
            closing,
            shear,
            parameters=parameters,
            smoothing=0.01,
            response_scale=1.0,
            detail_weights=np.zeros(4),
        )
        np.testing.assert_allclose(varied, base * 0.85)
        np.testing.assert_array_equal(np.sign(varied), np.sign(base))
        assert varied[-1] == 0


def test_independent_relief_fields_match_flat_grouped_geology_sample():
    world = generate_world_field(WorldgenConfig(seed=2026))
    points = np.random.default_rng(73).uniform(-1.2, 1.2, (1307, 3))
    sample = world.geology.sample(points)
    for name in (
        "convergent_relief",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
    ):
        np.testing.assert_allclose(
            getattr(world.geology, name).sample(points),
            getattr(sample, name),
            atol=1e-15,
        )


def test_response_smoothing_changes_only_fault_relief():
    config = WorldgenConfig(seed=2026)
    baseline = generate_world_field(config)
    smoothed = generate_world_field(
        replace(
            config,
            geology=replace(
                config.geology,
                fault=replace(config.geology.fault, motion_smoothing_width=0.25),
            ),
        )
    )
    points = np.random.default_rng(73).uniform(-1.2, 1.2, (1307, 3))
    from src.worldgen.geology.elevation import _pair_reliefs
    from src.worldgen.geology.inputs import _prepare_inputs

    source_positions = baseline.geology.warp.sample(points)
    baseline_prepared = _prepare_inputs(
        baseline.geology._processes.sources, source_positions
    )
    smoothed_prepared = _prepare_inputs(
        smoothed.geology._processes.sources, source_positions
    )
    np.testing.assert_array_equal(
        baseline_prepared.motion.query_indices,
        smoothed_prepared.motion.query_indices,
    )
    baseline_pairs = _pair_reliefs(
        baseline.geology._processes, source_positions, baseline_prepared
    )
    smoothed_pairs = _pair_reliefs(
        smoothed.geology._processes, source_positions, smoothed_prepared
    )
    for before_pairs, after_pairs in zip(
        baseline_pairs[2:4], smoothed_pairs[2:4], strict=True
    ):
        active = before_pairs != 0.0
        assert np.any(active)
        np.testing.assert_array_equal(
            np.sign(after_pairs[active]), np.sign(before_pairs[active])
        )
        assert np.all(np.abs(after_pairs[active]) < np.abs(before_pairs[active]))

    before = baseline.geology.sample(points)
    after = smoothed.geology.sample(points)
    for name in (
        "plate_ids",
        "crust_region_ids",
        "continental_mask",
        "continental_weight",
        "subduction_preference_strength",
        "max_plate_weight",
        "region_overlap",
        "convergence",
        "divergence",
        "shear",
    ):
        np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    for name in (
        "coastal_elevation",
        "convergent_relief",
        "divergent_relief",
        "volcanic_relief",
        "terrain_variation",
    ):
        np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    for name in ("transform_relief", "shear_relief"):
        assert np.any(getattr(before, name) != getattr(after, name))
        np.testing.assert_array_equal(
            getattr(smoothed.geology, name).sample(points), getattr(after, name)
        )


def test_fault_profile_partials_cover_width_distance_and_compact_support():
    distance, width = 0.21, 0.8
    value, d_distance, d_width = fault_profile_with_partials(distance, width)
    epsilon = 1e-6
    np.testing.assert_allclose(
        d_distance,
        (
            fault_profile_with_partials(distance + epsilon, width)[0]
            - fault_profile_with_partials(distance - epsilon, width)[0]
        )
        / (2.0 * epsilon),
        rtol=1e-7,
    )
    np.testing.assert_allclose(
        d_width,
        (
            fault_profile_with_partials(distance, width + epsilon)[0]
            - fault_profile_with_partials(distance, width - epsilon)[0]
        )
        / (2.0 * epsilon),
        rtol=1e-7,
    )
    assert value > 0.0 and d_distance < 0.0
    assert fault_profile_with_partials(width, width) == (0.0, 0.0, 0.0)
    broad, crest, broad_d, crest_d = collision_profile_with_partials(
        distance, width, 0.3
    )
    assert broad > 0.0 and crest > 0.0 and broad_d < 0.0 and crest_d < 0.0
    assert collision_profile_with_partials(width, width, 0.3) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )


def test_subduction_profile_partials_handle_arc_and_trench_channels():
    signed_distance, width = 0.25, 0.8
    values = subduction_profile_with_partials(signed_distance, width)
    epsilon = 1e-6
    d_distance = (
        subduction_profile_with_partials(signed_distance + epsilon, width)[0]
        - subduction_profile_with_partials(signed_distance - epsilon, width)[0]
    ) / (2.0 * epsilon)
    d_width = (
        subduction_profile_with_partials(signed_distance, width + epsilon)[0]
        - subduction_profile_with_partials(signed_distance, width - epsilon)[0]
    ) / (2.0 * epsilon)
    np.testing.assert_allclose(values[1], d_distance, rtol=1e-7)
    np.testing.assert_allclose(values[2], d_width, rtol=1e-7)
    assert values[3] > 0.0
    assert subduction_profile_with_partials(-0.1, width)[3] == 0.0


def test_ridge_detail_gradient_is_zero_at_clipped_noise_endpoints():
    field = RidgeDetailField(
        noise_seed=1729,
        config=replace(
            RidgeDetailConfig(),
            noise=NoiseConfig(octaves=1, base_frequency=0.0),
        ),
    )
    positions = np.array([[0.2, 0.3, 0.4], [-0.7, 0.1, 0.2]], dtype=np.float64)
    result = field.sample_with_gradient(positions)
    np.testing.assert_array_equal(result.values, field.sample(positions))
    np.testing.assert_array_equal(result.gradients, np.zeros((2, 3)))


def test_ridge_detail_gradient_tracks_spatial_noise_variation():
    field = RidgeDetailField(
        noise_seed=417,
        config=replace(
            RidgeDetailConfig(),
            noise=NoiseConfig(octaves=2, base_frequency=1.2),
        ),
    )
    positions = np.array([[0.31, -0.27, 0.19]], dtype=np.float64)
    sample = field.sample_with_gradient(positions)
    epsilon = 3e-3
    finite_difference = np.empty(3, dtype=np.float64)
    for axis in range(3):
        offset = np.zeros_like(positions)
        offset[0, axis] = epsilon
        finite_difference[axis] = (
            field.sample(positions + offset)[0] - field.sample(positions - offset)[0]
        ) / (2.0 * epsilon)
    assert np.linalg.norm(sample.gradients[0] - finite_difference) < (
        0.01 * np.linalg.norm(sample.gradients[0])
    )


def _polynomial_sample(positions, value_function, gradient_function, hessian):
    return ScalarHessianSample(
        value_function(positions),
        gradient_function(positions),
        np.broadcast_to(hessian, (len(positions), 3, 3)).copy(),
    )


def test_collision_hessian_profiles_match_gradients_and_c2_centers():
    positions = np.array([[0.13, -0.2, 0.1], [-0.17, 0.05, 0.2]])

    def distance(points):
        return 0.31 + points[:, 0] - 0.2 * points[:, 1]

    gradient = np.array([[1.0, -0.2, 0.0]])
    distance_sample = _polynomial_sample(
        positions,
        distance,
        lambda points: np.broadcast_to(gradient, (len(points), 3)).copy(),
        np.zeros((3, 3)),
    )
    broad, crest = collision_profile_with_hessian(distance_sample, 0.9, 0.35)
    step = 1e-5
    for axis in range(3):
        offset = np.zeros((1, 3))
        offset[0, axis] = step
        plus = _polynomial_sample(
            positions[:1] + offset,
            distance,
            lambda points: np.broadcast_to(gradient, (len(points), 3)).copy(),
            np.zeros((3, 3)),
        )
        minus = _polynomial_sample(
            positions[:1] - offset,
            distance,
            lambda points: np.broadcast_to(gradient, (len(points), 3)).copy(),
            np.zeros((3, 3)),
        )
        bp, cp = collision_profile_with_hessian(plus, 0.9, 0.35)
        bm, cm = collision_profile_with_hessian(minus, 0.9, 0.35)
        np.testing.assert_allclose(
            broad.hessians[0, :, axis],
            (bp.gradients[0] - bm.gradients[0]) / (2.0 * step),
            atol=2e-6,
        )
        np.testing.assert_allclose(
            crest.hessians[0, :, axis],
            (cp.gradients[0] - cm.gradients[0]) / (2.0 * step),
            atol=2e-6,
        )
    center = ScalarHessianSample(
        np.array([0.0]), np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 3, 3))
    )
    center_broad, center_crest = collision_profile_with_hessian(center, 0.9, 0.35)
    np.testing.assert_array_equal(center_broad.gradients, np.zeros((1, 3)))
    np.testing.assert_array_equal(center_broad.hessians, np.zeros((1, 3, 3)))
    np.testing.assert_array_equal(center_crest.gradients, np.zeros((1, 3)))
    np.testing.assert_array_equal(center_crest.hessians, np.zeros((1, 3, 3)))
    np.testing.assert_allclose(
        broad.values,
        [
            collision_profile_with_partials(abs(value), 0.9, 0.35)[0]
            for value in distance(positions)
        ],
        rtol=0.0,
        atol=1e-15,
    )


def test_collision_response_hessian_includes_ridge_cross_terms():
    position = np.array([[0.18, -0.11, 0.07]])

    def inputs(points):
        p = points
        plane = _polynomial_sample(
            p,
            lambda x: 0.12 + x[:, 0] + 0.2 * x[:, 1],
            lambda x: np.broadcast_to([[1.0, 0.2, 0.0]], (len(x), 3)).copy(),
            np.zeros((3, 3)),
        )
        convergence = _polynomial_sample(
            p,
            lambda x: 0.8 + x[:, 0] ** 2 + 0.3 * x[:, 1],
            lambda x: np.stack(
                (2.0 * x[:, 0], np.full(len(x), 0.3), np.zeros(len(x))), axis=1
            ),
            np.diag([2.0, 0.0, 0.0]),
        )
        ridge = _polynomial_sample(
            p,
            lambda x: 0.4 + 0.2 * x[:, 1] + x[:, 2] ** 2,
            lambda x: np.stack(
                (np.zeros(len(x)), np.full(len(x), 0.2), 2.0 * x[:, 2]), axis=1
            ),
            np.diag([0.0, 0.0, 2.0]),
        )
        return plane, convergence, ridge

    def response(points):
        plane, convergence, ridge = inputs(points)
        return collision_response_with_hessian(
            plane,
            convergence,
            parameters=(0.8, 1.3, 0.3),
            response_scale=0.7,
            ridge_weights=ridge,
            ridge_blend=0.4,
        )

    result = response(position)
    plane, convergence, ridge = inputs(position)
    lower_values, lower_gradients = collision_response_with_gradient(
        plane.values,
        convergence.values,
        plane.gradients,
        convergence.gradients,
        ridge.values,
        ridge.gradients,
        (0.8, 1.3, 0.3),
        0.7,
        0.4,
    )
    np.testing.assert_allclose(result.values, lower_values, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(
        result.gradients, lower_gradients, rtol=1e-13, atol=1e-14
    )
    step = 1e-5
    for axis in range(3):
        offset = np.zeros((1, 3))
        offset[0, axis] = step
        np.testing.assert_allclose(
            result.hessians[0, :, axis],
            (
                response(position + offset).gradients[0]
                - response(position - offset).gradients[0]
            )
            / (2.0 * step),
            rtol=3e-5,
            atol=3e-7,
        )


def test_subduction_hessian_centers_support_polarity_and_arc_only_detail():
    positions = np.array([[0.11, 0.07, -0.13], [-0.22, 0.1, 0.04]])

    def distance(points):
        return 0.03 + points[:, 0] - 0.15 * points[:, 1]

    gradient = np.array([[1.0, -0.15, 0.0]])
    sample = _polynomial_sample(
        positions,
        distance,
        lambda points: np.broadcast_to(gradient, (len(points), 3)).copy(),
        np.zeros((3, 3)),
    )
    result = subduction_profile_with_hessian(sample, 0.8)
    np.testing.assert_allclose(
        result.values,
        np.array([subduction_profile(value, 0.8) for value in distance(positions)]),
        atol=1e-15,
    )
    step = 1e-5
    for axis in range(3):
        offset = np.zeros((1, 3))
        offset[0, axis] = step
        plus = subduction_profile_with_hessian(
            _polynomial_sample(
                positions[:1] + offset,
                distance,
                lambda points: np.broadcast_to(gradient, (len(points), 3)).copy(),
                np.zeros((3, 3)),
            ),
            0.8,
        )
        minus = subduction_profile_with_hessian(
            _polynomial_sample(
                positions[:1] - offset,
                distance,
                lambda points: np.broadcast_to(gradient, (len(points), 3)).copy(),
                np.zeros((3, 3)),
            ),
            0.8,
        )
        np.testing.assert_allclose(
            result.hessians[0, :, axis],
            (plus.gradients[0] - minus.gradients[0]) / (2.0 * step),
            atol=2e-5,
        )
    center = ScalarHessianSample(
        np.array([0.0]), np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 3, 3))
    )
    centered = subduction_profile_with_hessian(center, 0.8)
    assert centered.gradients[0, 0] == 0.0
    assert centered.hessians[0, 0, 0] == 0.0

    detail = ScalarHessianSample(
        np.array([0.6, 0.4]),
        np.zeros((2, 3)),
        np.zeros((2, 3, 3)),
    )
    convergence = ScalarHessianSample(np.ones(2), np.zeros((2, 3)), np.zeros((2, 3, 3)))
    polarity_b = ScalarHessianSample(np.ones(2), np.zeros((2, 3)), np.zeros((2, 3, 3)))
    polarity_a = ScalarHessianSample(np.zeros(2), np.zeros((2, 3)), np.zeros((2, 3, 3)))
    oriented_b = subduction_response_with_hessian(
        sample,
        convergence,
        polarity_b,
        parameters=(0.8, 1.0, 1.5, 1.0),
        response_scale=1.0,
    )
    detailed_b = subduction_response_with_hessian(
        sample,
        convergence,
        polarity_b,
        parameters=(0.8, 1.0, 1.5, 1.0),
        response_scale=1.0,
        detail_weights=detail,
        arc_strength=0.7,
    )
    lower_values, lower_gradients = subduction_response_with_gradient(
        sample.values,
        convergence.values,
        polarity_b.values,
        sample.gradients,
        convergence.gradients,
        polarity_b.gradients,
        detail.values,
        detail.gradients,
        (0.8, 1.0, 1.5, 1.0),
        1.0,
        0.7,
    )
    np.testing.assert_allclose(detailed_b.values, lower_values, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(
        detailed_b.gradients, lower_gradients, rtol=1e-13, atol=1e-14
    )
    oriented_a = subduction_response_with_hessian(
        sample,
        convergence,
        polarity_a,
        parameters=(0.8, 1.0, 1.5, 1.0),
        response_scale=1.0,
    )
    np.testing.assert_allclose(
        oriented_b.values,
        np.array(
            [
                subduction_profile(value, 0.8) / np.sqrt(2.0)
                for value in distance(positions)
            ]
        ),
    )
    np.testing.assert_allclose(
        oriented_a.values,
        np.array(
            [
                subduction_profile(-value, 0.8) / np.sqrt(2.0)
                for value in distance(positions)
            ]
        ),
    )
    np.testing.assert_allclose(
        detailed_b.values[1] - oriented_b.values[1],
        0.0,
        atol=1e-15,
    )
    assert detailed_b.values[0] != oriented_b.values[0]

    def full_response(points):
        d = _polynomial_sample(
            points,
            lambda x: 0.12 + x[:, 0] - 0.1 * x[:, 1],
            lambda x: np.broadcast_to([[1.0, -0.1, 0.0]], (len(x), 3)).copy(),
            np.zeros((3, 3)),
        )
        motion = _polynomial_sample(
            points,
            lambda x: 0.8 + x[:, 0] ** 2 + 0.2 * x[:, 2],
            lambda x: np.stack(
                (2.0 * x[:, 0], np.zeros(len(x)), np.full(len(x), 0.2)),
                axis=1,
            ),
            np.diag([2.0, 0.0, 0.0]),
        )
        polarity = _polynomial_sample(
            points,
            lambda x: 0.45 + 0.1 * x[:, 1],
            lambda x: np.broadcast_to([[0.0, 0.1, 0.0]], (len(x), 3)).copy(),
            np.zeros((3, 3)),
        )
        arc_detail = _polynomial_sample(
            points,
            lambda x: 0.5 + x[:, 2] ** 2,
            lambda x: np.stack(
                (np.zeros(len(x)), np.zeros(len(x)), 2.0 * x[:, 2]), axis=1
            ),
            np.diag([0.0, 0.0, 2.0]),
        )
        return subduction_response_with_hessian(
            d,
            motion,
            polarity,
            parameters=(0.8, 1.2, 1.4, 0.9),
            response_scale=0.75,
            detail_weights=arc_detail,
            arc_strength=0.3,
        )

    response_point = np.array([[0.14, -0.08, 0.11]])
    response_sample = full_response(response_point)
    for axis in range(3):
        offset = np.zeros((1, 3))
        offset[0, axis] = 1e-5
        np.testing.assert_allclose(
            response_sample.hessians[0, :, axis],
            (
                full_response(response_point + offset).gradients[0]
                - full_response(response_point - offset).gradients[0]
            )
            / 2e-5,
            rtol=4e-5,
            atol=4e-7,
        )

    support_distance = ScalarHessianSample(
        np.array([-0.8 * 0.2, 0.8 * (0.25 + 0.2)]),
        np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        np.zeros((2, 3, 3)),
    )
    support = subduction_profile_with_hessian(support_distance, 0.8)
    np.testing.assert_allclose(support.values, np.zeros(2), atol=1e-15)
    np.testing.assert_allclose(support.gradients, np.zeros((2, 3)), atol=1e-14)
    np.testing.assert_allclose(support.hessians, np.zeros((2, 3, 3)), atol=1e-13)
