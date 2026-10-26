from dataclasses import fields, replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.hydrology.ocean import OceanConfig, OceanField


def test_water_fills_entire_sea_level_volume_with_smooth_surface():
    water = OceanField(OceanConfig(transition_width_percent=50.0))
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.7, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.0, 0.0, 0.9],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.25],
            [0.0, 0.0, 2.0],
        ]
    )
    sample = water.sample_with_hessian(points)
    np.testing.assert_array_equal(sample.values[:3], [1.0, 1.0, 1.0])
    assert 0.5 < sample.values[3] < 1.0
    np.testing.assert_array_equal(sample.values[4:], [0.5, 0.0, 0.0])
    np.testing.assert_array_equal(sample.gradients[[0, 1, 2, 5, 6]], 0.0)
    np.testing.assert_array_equal(sample.hessians[[0, 1, 2, 5, 6]], 0.0)
    np.testing.assert_array_equal(water.sample(np.eye(3)), [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(water.sample(points), sample.values)


def test_water_surface_derivatives_and_empty_queries():
    water = OceanField(OceanConfig(transition_width_percent=40.0))
    points = np.array([[0.2, 0.1, 0.95], [-0.1, -0.2, 0.93]])
    sample = water.sample_with_hessian(points)
    lower = water.sample_with_gradient(points)
    np.testing.assert_array_equal(sample.values, lower.values)
    np.testing.assert_array_equal(sample.gradients, lower.gradients)
    step = 1e-6
    gradient = np.column_stack(
        [
            (water.sample(points + step * axis) - water.sample(points - step * axis))
            / (2 * step)
            for axis in np.eye(3)
        ]
    )
    hessian = np.stack(
        [
            (
                water.sample_with_gradient(points + step * axis).gradients
                - water.sample_with_gradient(points - step * axis).gradients
            )
            / (2 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(sample.gradients, gradient, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(sample.hessians, hessian, rtol=1e-7, atol=1e-8)
    empty = water.sample_with_hessian(np.empty((0, 3)))
    for name, shape in (
        ("values", (0,)),
        ("gradients", (0, 3)),
        ("hessians", (0, 3, 3)),
    ):
        assert getattr(empty, name).shape == shape
        assert not getattr(empty, name).flags.writeable
        assert not getattr(sample, name).flags.writeable


def test_sea_level_moves_water_independently_of_crust_relief_and_planet_radius():
    config = WorldgenConfig(seed=2026)
    original = generate_world_field(config)
    altered = generate_world_field(
        replace(
            config,
            hydrology=replace(
                config.hydrology,
                ocean=replace(
                    config.hydrology.ocean,
                    sea_level_height_percent=10.0,
                    transition_width_percent=4.0,
                ),
            ),
            planet=replace(config.planet, radius_m=2.0 * config.planet.radius_m),
        )
    )
    points = np.random.default_rng(17).normal(size=(129, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    base = original.sample_world(points)
    changed = altered.sample_world(points)
    for item in fields(base.geology):
        np.testing.assert_array_equal(
            getattr(base.geology, item.name), getattr(changed.geology, item.name)
        )
    np.testing.assert_array_equal(
        base.climate.temperature_c, changed.climate.temperature_c
    )
    continental = original.geology.crust.sample(points).continental
    assert np.any(continental) and np.any(~continental)
    np.testing.assert_allclose(original.hydrology.ocean.sample(points), 0.5, atol=1e-13)
    np.testing.assert_array_equal(
        altered.hydrology.ocean.sample(points), np.ones(len(points))
    )
    changed_geology = generate_world_field(
        replace(
            config,
            geology=replace(
                config.geology,
                crust=replace(
                    config.geology.crust, continental_seeds=18, oceanic_seeds=6
                ),
                variation=replace(config.geology.variation, amplitude_percent=1.0),
            ),
        )
    )
    assert np.any(
        original.geology.material.sample(points).continental_weight
        != changed_geology.geology.material.sample(points).continental_weight
    )
    np.testing.assert_array_equal(
        original.hydrology.ocean.sample(points),
        changed_geology.hydrology.ocean.sample(points),
    )
