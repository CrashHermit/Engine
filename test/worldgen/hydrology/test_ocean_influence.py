from dataclasses import replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.field.volume import SphericalVolumeConfig, SphericalVolumeField
from src.worldgen.generate import generate_world_field
from src.worldgen.hydrology.config import HydrologyConfig
from src.worldgen.hydrology.generate import generate_hydrology_field


def test_ocean_influence_uses_warped_surface_geography_at_every_radius():
    config = WorldgenConfig(seed=2026)
    config = replace(
        config,
        geology=replace(
            config.geology,
            coastal=replace(config.geology.coastal, coastline_weight=0.6),
        ),
    )
    world = generate_world_field(config)
    points = np.random.default_rng(73).normal(size=(128, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    expected = 0.6 - world.geology.continental_weight.sample(points)
    assert np.any(expected < -0.1)
    assert np.any(expected > 0.2)
    for radius in (0.5, 1.0, 1.75):
        margin = world.hydrology.coastal_margin.sample(points * radius)
        influence = world.hydrology.ocean_influence.sample(points * radius)
        np.testing.assert_allclose(margin, expected, atol=2e-6)
        np.testing.assert_array_equal(influence[expected < -0.1], 0.0)
        np.testing.assert_array_equal(influence[expected > 0.2], 1.0)


def test_ocean_influence_differentiates_through_the_surface_projection():
    weight = SphericalVolumeField(
        SphericalVolumeConfig(center=(1.0, 0.0, 0.0), transition_width=1.0)
    )
    influence = generate_hydrology_field(
        HydrologyConfig(ocean_transition_width=0.3),
        continental_weight=weight,
        coastline_weight=0.4,
    ).ocean_influence
    point = np.array([[0.8, 1.8, 0.2]])
    sample = influence.sample_with_hessian(point)
    assert 0 < sample.values[0] < 1
    np.testing.assert_array_equal(influence.sample(point), sample.values)
    step = 1e-5
    for axis, delta in enumerate(np.eye(3) * step):
        before = influence.sample_with_gradient(point - delta)
        after = influence.sample_with_gradient(point + delta)
        np.testing.assert_allclose(
            (after.values - before.values) / (2 * step),
            sample.gradients[:, axis],
            atol=1e-7,
        )
        np.testing.assert_allclose(
            (after.gradients - before.gradients) / (2 * step),
            sample.hessians[:, :, axis],
            atol=1e-7,
        )
    empty = influence.sample_with_hessian(np.empty((0, 3)))
    for array, shape in zip(
        (empty.values, empty.gradients, empty.hessians),
        ((0,), (0, 3), (0, 3, 3)),
        strict=True,
    ):
        assert array.shape == shape
        assert not array.flags.writeable
