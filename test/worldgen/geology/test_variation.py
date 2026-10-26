from dataclasses import replace

import numpy as np

from src.worldgen.field.noise import NoiseConfig
from src.worldgen.geology.variation import TerrainVariationConfig, TerrainVariationField
from src.worldgen.geometry.icosphere import generate_icosphere


def test_amplitude_controls_bounded_signed_displacement():
    positions, _ = generate_icosphere(5)
    config = TerrainVariationConfig(amplitude_percent=0.01)
    field = TerrainVariationField(config, noise_seed=17)
    values = field.sample(positions) * 1_000_000.0
    doubled = (
        replace(
            field,
            config=replace(config, amplitude_percent=0.02),
        ).sample(positions)
        * 1_000_000.0
    )
    disabled = (
        replace(
            field,
            config=replace(config, amplitude_percent=0.0),
        ).sample(positions)
        * 1_000_000.0
    )

    assert np.any(values > 0.0)
    assert np.any(values < 0.0)
    assert np.max(np.abs(values)) <= 100.0
    np.testing.assert_array_equal(doubled, values * 2.0)
    np.testing.assert_array_equal(disabled, np.zeros(len(positions)))


def test_fraction_sampling_is_volumetric_immutable_and_query_independent():
    positions = np.random.default_rng(411).uniform(-1.6, 1.6, size=(257, 3))
    assert np.any(np.linalg.norm(positions, axis=1) != 1.0)

    config = TerrainVariationConfig(amplitude_percent=0.4)
    field = TerrainVariationField(config, noise_seed=17)
    values = field.sample(positions)

    assert np.all(np.isfinite(values))
    assert np.min(values) < 0.0 < np.max(values)
    assert np.max(np.abs(values)) <= config.amplitude_percent / 100.0
    assert not values.flags.writeable
    np.testing.assert_array_equal(field.sample(positions), values)
    np.testing.assert_array_equal(
        np.concatenate(
            (
                field.sample(positions[:71]),
                field.sample(positions[71:193]),
                field.sample(positions[193:]),
            )
        ),
        values,
    )
    permutation = np.random.default_rng(29).permutation(len(positions))
    np.testing.assert_array_equal(
        field.sample(positions[permutation]), values[permutation]
    )

    doubled = replace(field, config=replace(config, amplitude_percent=0.8)).sample(
        positions
    )
    np.testing.assert_array_equal(doubled, 2.0 * values)

    disabled = replace(field, config=replace(config, amplitude_percent=0.0)).sample(
        positions
    )
    empty = field.sample(np.empty((0, 3)))
    for zeros in (disabled, empty):
        assert zeros.dtype == np.float64
        assert not zeros.flags.writeable
        np.testing.assert_array_equal(zeros, np.zeros(len(zeros)))


def test_variation_hessian_matches_gradient_and_zero_amplitude_is_readonly():
    field = TerrainVariationField(
        TerrainVariationConfig(
            amplitude_percent=0.4, noise=NoiseConfig(octaves=1, base_frequency=1.0)
        ),
        noise_seed=117,
    )
    points = np.array([[0.31, -0.14, 0.27], [-0.2, 0.11, 0.42]])
    sampled = field.sample_with_hessian(points)
    step = 1e-4
    numerical = np.stack(
        [
            (
                field.sample_with_gradient(points + step * axis).gradients
                - field.sample_with_gradient(points - step * axis).gradients
            )
            / (2 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(sampled.hessians, numerical, rtol=0.02, atol=2e-5)
    np.testing.assert_allclose(
        sampled.hessians,
        sampled.hessians.transpose(0, 2, 1),
        rtol=0.0,
        atol=8 * np.finfo(np.float32).eps * np.max(np.abs(sampled.hessians)),
    )
    assert not sampled.hessians.flags.writeable
    zero = replace(
        field, config=replace(field.config, amplitude_percent=0.0)
    ).sample_with_hessian(points)
    assert not zero.hessians.flags.writeable
    np.testing.assert_array_equal(zero.values, 0.0)
    np.testing.assert_array_equal(zero.gradients, 0.0)
    np.testing.assert_array_equal(zero.hessians, 0.0)


def test_variation_is_continuous_across_spherical_coordinate_seams():
    field = TerrainVariationField(TerrainVariationConfig(), noise_seed=17)
    positions = np.array(
        [
            [-1.0, -1e-7, 0.2],
            [-1.0, 1e-7, 0.2],
            [-1e-7, 0.0, 1.0],
            [1e-7, 0.0, 1.0],
        ]
    )
    positions /= np.linalg.norm(positions, axis=1, keepdims=True)
    values = field.sample(positions) * 6_371_000.0

    assert abs(values[0] - values[1]) < 0.01
    assert abs(values[2] - values[3]) < 0.01
