import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.field.compose import ConstantScalarField
from src.worldgen.generate import generate_world_field
from src.worldgen.geology.erosion import DirectionalErosionField


def test_directional_erosion_cuts_generated_slopes_independently_of_batching():
    world = generate_world_field(WorldgenConfig(seed=2026))
    points = np.random.default_rng(42).normal(size=(48, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    field = DirectionalErosionField(world.geology.elevation, 0.012, 0.00004)
    cuts = field.sample(points)
    assert np.any(cuts < -1e-7)
    assert np.all((-0.00006 <= cuts) & (cuts <= 0))
    np.testing.assert_allclose(
        cuts,
        np.concatenate([field.sample(p) for p in np.array_split(points, 3)]),
        atol=1e-14,
    )


def test_directional_erosion_leaves_flat_terrain_alone():
    field = DirectionalErosionField(ConstantScalarField(0.01), 0.012, 0.00004)
    np.testing.assert_array_equal(field.sample(np.eye(3)), 0)
    assert field.sample(np.empty((0, 3))).shape == (0,)
