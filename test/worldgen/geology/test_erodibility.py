from dataclasses import replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.field.noise import NoiseConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.geology.erodibility import ErodibilityConfig, ErodibilityField


def test_erodibility_range_batching_seed_and_constant_material():
    config = ErodibilityConfig(midpoint=0.4, variation_strength=0.2)
    field = ErodibilityField(config, noise_seed=123)
    points = np.random.default_rng(91).uniform(-2.0, 2.0, (129, 3))
    points.setflags(write=False)
    values = field.sample(points)
    assert np.all((values >= 0.2) & (values <= 0.6))
    np.testing.assert_array_equal(values, ErodibilityField(config, 123).sample(points))
    assert not np.array_equal(values, ErodibilityField(config, 124).sample(points))
    np.testing.assert_array_equal(field.sample(points[::3]), values[::3])
    order = np.array([9, 1, 128, 0, 9])
    np.testing.assert_array_equal(field.sample(points[order]), values[order])
    np.testing.assert_array_equal(
        np.concatenate([field.sample(points[:61]), field.sample(points[61:])]), values
    )
    assert not values.flags.writeable

    constant = ErodibilityField(replace(config, variation_strength=0.0), 123)
    sampled = constant.sample_with_gradient(points)
    np.testing.assert_array_equal(sampled.values, np.full(len(points), 0.4))
    np.testing.assert_array_equal(sampled.gradients, np.zeros((len(points), 3)))
    empty = field.sample_with_gradient(np.empty((0, 3)))
    assert field.sample(np.empty((0, 3))).shape == (0,)
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert not empty.values.flags.writeable
    assert not empty.gradients.flags.writeable


def test_erodibility_source_and_warped_gradients_match_xyz_changes():
    config = WorldgenConfig(seed=2026)
    config = replace(
        config,
        geology=replace(
            config.geology,
            erodibility=ErodibilityConfig(
                midpoint=0.6,
                variation_strength=0.25,
                noise=NoiseConfig(octaves=1, base_frequency=1.2),
            ),
        ),
        warp=replace(config.warp, iterations=1, amplitude=0.1),
        warp_noise=replace(config.warp_noise, octaves=1),
    )
    world = generate_world_field(config)
    points = np.array([[0.0, 0.0, 0.0], [1.3, -0.2, 0.7], [-0.31, 0.42, 0.19]])
    field = world.geology.erodibility
    sample = field.sample_with_gradient(points)
    np.testing.assert_array_equal(sample.values, field.sample(points))
    step = 1e-3
    numerical = np.column_stack(
        [
            (
                field.sample(points + np.eye(3)[axis] * step)
                - field.sample(points - np.eye(3)[axis] * step)
            )
            / (2.0 * step)
            for axis in range(3)
        ]
    )
    np.testing.assert_allclose(sample.gradients, numerical, rtol=2e-3, atol=2e-5)
    assert not sample.values.flags.writeable
    assert not sample.gradients.flags.writeable
