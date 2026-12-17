"""Run: uv run python experiments/ocean-first/nested.py"""

from math import atan2, hypot

import numpy as np
from scipy.optimize import brentq

from insertion import (
    COUNT,
    INNER,
    POLE,
    WIDTH,
    direction,
    predictions,
    profile,
    surface,
    warped,
)
from topology import Components, HEIGHT_TOL, POSITION_TOL, classify, discover, tangent


# Coordinates in the original basin's longitude and vertical scales.
LOW, CENTER, HIGH = -0.15, -0.08, -0.03
HALF_WIDTH = 0.03 * WIDTH


def insert(parent, scale):
    low, high = LOW * scale, HIGH * scale
    center = parent(direction(0, CENTER * scale))[0]
    depth = 0.012 * scale
    # In this slab dH/dz >= 1 - 8 |LOW| (1 - |LOW|)^2 > 0.
    # H increases with absolute longitude, so these bound both horizontal edges.
    assert 1 - 8 * abs(LOW) * (1 + LOW) ** 2 > 0
    assert parent(direction(HALF_WIDTH, low))[0] < center - depth
    assert parent(direction(0, high))[0] > center + depth

    def sample(p):
        h, g = parent(p)
        x, y, z = p
        if not low < z < high:
            return h, g
        u = atan2(y, x) / HALF_WIDTH
        v = (h - center) / depth
        r = hypot(u, v)
        if r >= 1:
            return h, g
        # The second chart coordinate follows the modified ground, not z.
        factor = 8 * (1 - r) ** 2
        grad = (1 + factor * v) * g
        da = depth * factor * u / (HALF_WIDTH * (x * x + y * y))
        grad[0] -= y * da
        grad[1] += x * da
        return h - depth * profile(r), grad

    def location(u, v):
        # Unique inverse on this patch. Only needed to report XYZ, not spill heights.
        lon = u * HALF_WIDTH
        target = center + v * depth
        z = brentq(
            lambda z: parent(direction(lon, z))[0] - target, low, high, xtol=1e-15
        )
        return direction(lon, z)

    pair = [
        (location(0, -r), center - depth * (r + profile(r)), index)
        for r, index in ((INNER, 0), (0.5, 1))
    ]
    return sample, location, pair


def verify_patch(parent, nested, location):
    for u, v in ((0, -1), (0, 1), (-1, 0), (1, 0), (0.8, 0.6), (0.6, -0.8)):
        p = location(u, v)
        h, g = nested(p)
        old_h, old_g = parent(p)
        assert abs(h - old_h) < HEIGHT_TOL and np.linalg.norm(g - old_g) < 1e-10
    for u, v in ((0.2, 0.3), (-0.4, -0.5), (0.6, -0.1)):
        p = location(u, v)
        h, g = nested(p)
        assert h < parent(p)[0] < p[2]
        numeric = [
            (nested(p + d)[0] - nested(p - d)[0]) / 2e-7 for d in 1e-7 * np.eye(3)
        ]
        assert np.allclose(g, numeric, atol=1e-8, rtol=1e-7)


def trial(seed):
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.42, 0.64)
    signs = [-1] + [0] * (COUNT - 1)
    scales = [scale] * COUNT
    parent = surface(signs, scales)
    nested, location, pair = insert(parent, scale)
    verify_patch(parent, nested, location)
    original = list(predictions(signs, scales, 0))
    for p, _, _ in original:
        h, g = parent(p)
        new_h, new_g = nested(p)
        assert h == new_h and np.array_equal(g, new_g)
    parent_min, parent_spill = original[2:]
    child_min, child_spill = pair
    assert parent_min[1] < child_min[1] < child_spill[1] < parent_spill[1]

    # Local search knows the insertion footprint, but not either critical point.
    starts = [location(*uv) for uv in rng.uniform(-1, 1, size=(64, 2))]
    for strength in (0, 0.8, 2.0):
        sample = warped(nested, strength) if strength else nested

        def world(p):
            return direction(atan2(p[1], p[0]) - strength * p[2], p[2])

        expected = original + pair
        critical = []
        for p, height, index in expected:
            point = world(p)
            value, gradient = tangent(sample, point)
            assert abs(value - height) < HEIGHT_TOL and np.linalg.norm(gradient) < 1e-10
            c = classify(sample, point)
            assert c.index == index
            critical.append(c)
        found = discover(sample, [world(p) for p in starts])
        for c in found:
            assert any(
                c.index == e.index and np.linalg.norm(c.point - e.point) < POSITION_TOL
                for e in critical
            )
        hits = sum(
            any(np.linalg.norm(world(p) - c.point) < POSITION_TOL for c in found)
            for p, _, _ in pair
        )
        graph = Components(sample, critical)
        assert len(graph.links) == 2
        points = [-POLE, world(parent_min[0]), world(child_min[0])]
        for spill in (child_spill[1], parent_spill[1]):
            for offset in (-1e-8, 0, 1e-8):
                level = spill + offset
                ocean, outer, inner = graph.labels(points, level)
                assert min(ocean, outer, inner) >= 0
                assert (inner == outer) == (level > child_spill[1])
                assert (outer == ocean) == (inner == ocean) == (level > parent_spill[1])
        print(
            f"{seed=} twist={strength} local roots={hits}/2 child spill={child_spill[1]:.9f} parent spill={parent_spill[1]:.9f}"
        )


if __name__ == "__main__":
    for seed in (7, 42, 123):
        trial(seed)
