from dataclasses import replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field


def test_volcanic_relief_is_added_once_and_does_not_change_other_geology():
    config = WorldgenConfig(seed=123)
    enabled = generate_world_field(config)
    disabled = generate_world_field(
        replace(
            config,
            geology=replace(
                config.geology,
                volcanism=replace(config.geology.volcanism, relief_height_percent=0),
            ),
        )
    )
    positions = np.random.default_rng(94).uniform(-1.3, 1.3, (1307, 3))
    rods = enabled.geology.volcanism.hotspots
    rod_centers = rods.directions * (rods.lengths * 0.5)[:, None]
    positions = np.concatenate((positions, rod_centers))
    a = enabled.sample_world(positions).geology
    b = disabled.sample_world(positions).geology
    assert np.any(a.volcanic_relief > 0)
    np.testing.assert_allclose(a.elevation - b.elevation, a.volcanic_relief, atol=1e-15)
    np.testing.assert_array_equal(
        enabled.geology.elevation.sample(positions), a.elevation
    )
    for name in a.__dataclass_fields__:
        if name in ("volcanic_relief", "elevation"):
            continue
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    np.testing.assert_array_equal(a.volcanic_strength, b.volcanic_strength)
    np.testing.assert_array_equal(b.volcanic_relief, np.zeros(len(positions)))
    np.testing.assert_allclose(
        enabled.geology.volcanism.sample(positions).relief,
        a.volcanic_relief,
        atol=1e-15,
    )
