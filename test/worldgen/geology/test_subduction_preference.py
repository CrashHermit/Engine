import numpy as np

from src.worldgen.field.region_influence import (
    RegionInfluenceConfig,
    RegionInfluenceField,
)
from src.worldgen.field.voronoi import VoronoiField3D
from src.worldgen.geology.crust import CrustField
from src.worldgen.geology.material import (
    ContinentalWeightField,
    CrustInfluenceField,
    continental_response_derivative,
    continental_response_second_derivative,
)
from src.worldgen.geology.subduction_preference import (
    PolarityConfig,
    SubductionPreferenceField,
    overriding_weight_derivative,
    overriding_weight_second_derivative,
    overriding_weights,
)


def _preference(seeds, labels, transition_half_width=0.5):
    partition = VoronoiField3D(np.asarray(seeds, dtype=np.float64))
    regions = RegionInfluenceField(
        partition, RegionInfluenceConfig(transition_half_width)
    )
    crust = CrustField(partition, np.asarray(labels, dtype=np.bool_))
    return SubductionPreferenceField(crust, regions), regions


def test_preference_vectors_retain_seed_and_label_direction():
    seeds = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
    points = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    continental, regions = _preference(seeds, [True, False])
    reversed_material, _ = _preference(seeds, [False, True])

    vectors = continental.sample(points)
    np.testing.assert_array_equal(vectors[0], [1.0, 0.0, 0.0])
    assert 0.0 < vectors[1, 0] < vectors[0, 0]
    np.testing.assert_allclose(vectors[:, 1:], 0.0)
    np.testing.assert_allclose(reversed_material.sample(points), -vectors)
    np.testing.assert_array_equal(
        continental.sample_from_regions(points, regions.sample(points)), vectors
    )
    assert not vectors.flags.writeable


def test_preference_field_is_query_set_independent_and_has_typed_empty_output():
    field, _ = _preference([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], [True, False])
    points = np.random.default_rng(31).uniform(-1.0, 1.0, size=(17, 3))
    full = field.sample(points)
    split = np.concatenate((field.sample(points[:5]), field.sample(points[5:])))
    permutation = np.random.default_rng(32).permutation(len(points))
    reordered = np.empty_like(full)
    reordered[permutation] = field.sample(points[permutation])
    np.testing.assert_array_equal(split, full)
    np.testing.assert_array_equal(reordered, full)

    empty = field.sample(np.empty((0, 3)))
    assert empty.shape == (0, 3)
    assert empty.dtype == np.float64
    assert not empty.flags.writeable


def test_preference_jacobian_uses_vector_sample_contract():
    field, regions = _preference([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], [True, False])
    points = np.array([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.0]])
    memberships, gradients = regions.sample_with_gradient(points)
    differential = field.sample_with_jacobian(points, memberships, gradients)

    np.testing.assert_array_equal(differential.values, field.sample(points))
    assert differential.jacobians.shape == (2, 3, 3)
    assert not differential.values.flags.writeable
    assert not differential.jacobians.flags.writeable


def test_polarity_weights_separate_seeded_bias_from_preference():
    preference = np.array([-0.2, 0.0, 0.2])
    seeded_sign = np.ones(3)
    seeded = overriding_weights(preference, seeded_sign, directed=False)
    np.testing.assert_array_equal(
        seeded, overriding_weights(-preference, seeded_sign, directed=False)
    )

    directed = overriding_weights(preference, seeded_sign, directed=True)
    assert np.all(np.diff(directed) > 0.0)
    reversed_sides = overriding_weights(
        -preference,
        -seeded_sign,
        directed=True,
    )
    np.testing.assert_allclose(directed + reversed_sides, 1.0, atol=1e-14)

    configured = overriding_weights(
        preference,
        seeded_sign,
        directed=True,
        config=PolarityConfig(preference_scale=0.5, seeded_bias=0.0),
    )
    assert np.all(np.diff(configured) > 0.0)
    assert np.ptp(configured) < np.ptp(directed)


def test_preference_hessians_match_jacobian_differences_and_shared_inputs():
    field, regions = _preference(
        [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.8, 0.0]],
        [True, False, True],
        0.6,
    )
    points = np.array([[0.05, 0.42, 0.11], [-0.13, 0.35, -0.08]])
    sample, gradients, hessians = regions.sample_with_hessian(points)
    result = field.sample_with_hessian(points, sample, gradients, hessians)
    step = 1e-5
    numerical = np.empty_like(result.hessians)
    for axis in range(3):
        positive = points.copy()
        negative = points.copy()
        positive[:, axis] += step
        negative[:, axis] -= step
        numerical[:, :, :, axis] = (
            field.sample_with_jacobian(positive).jacobians
            - field.sample_with_jacobian(negative).jacobians
        ) / (2.0 * step)
    np.testing.assert_allclose(result.hessians, numerical, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(
        result.hessians, result.hessians.swapaxes(-1, -2), atol=1e-14
    )
    lower_order = field.sample_with_jacobian(points, sample, gradients)
    np.testing.assert_array_equal(result.values, field.sample(points))
    np.testing.assert_array_equal(result.values, lower_order.values)
    np.testing.assert_array_equal(result.jacobians, lower_order.jacobians)
    assert not result.hessians.flags.writeable

    empty = field.sample_with_hessian(np.empty((0, 3)))
    assert empty.values.shape == (0, 3)
    assert empty.jacobians.shape == (0, 3, 3)
    assert empty.hessians.shape == (0, 3, 3, 3)
    assert not empty.hessians.flags.writeable


def test_material_scalar_view_and_response_second_derivative():
    field, regions = _preference([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [True, False])
    material = CrustInfluenceField(field.crust, regions)
    scalar = ContinentalWeightField(material)
    points = np.array([[-0.1, 0.03, 0.02], [0.12, -0.04, 0.01]])
    sample, gradients, hessians = regions.sample_with_hessian(points)
    aggregate, expected_gradients, expected_hessians = (
        material.sample_from_regions_with_hessian(sample, gradients, hessians)
    )
    result = scalar.sample_with_hessian(points)
    np.testing.assert_array_equal(result.values, aggregate.continental_weight)
    np.testing.assert_array_equal(result.values, scalar.sample(points))
    gradient_result = scalar.sample_with_gradient(points)
    np.testing.assert_array_equal(result.gradients, expected_gradients)
    np.testing.assert_array_equal(result.gradients, gradient_result.gradients)
    np.testing.assert_array_equal(result.hessians, expected_hessians)
    assert not result.hessians.flags.writeable

    values = np.array([0.37, 0.52])
    step = 1e-5
    numerical = (
        continental_response_derivative(values + step)
        - continental_response_derivative(values - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        continental_response_second_derivative(values), numerical, rtol=1e-7
    )


def test_overriding_weight_second_derivative_and_undirected_zero():
    values = np.array([-0.23, 0.08, 0.31])
    signs = np.array([-1.0, 1.0, -1.0])
    config = PolarityConfig(preference_scale=0.7, seeded_bias=0.12)
    step = 1e-5
    numerical = (
        overriding_weight_derivative(values + step, signs, directed=True, config=config)
        - overriding_weight_derivative(
            values - step, signs, directed=True, config=config
        )
    ) / (2.0 * step)
    np.testing.assert_allclose(
        overriding_weight_second_derivative(
            values, signs, directed=True, config=config
        ),
        numerical,
        rtol=1e-7,
        atol=1e-9,
    )
    np.testing.assert_array_equal(
        overriding_weight_second_derivative(
            values, signs, directed=False, config=config
        ),
        np.zeros_like(values),
    )
