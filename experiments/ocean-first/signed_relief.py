"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py --signed"""

import numpy as np
from scipy.spatial import ConvexHull

from branching import elevation, highs, network, rounded, unit
from constructive import RADII
from provinces import SEEDS
from recursive_crust import chart


def patches(tips, scale, seed):
    rng = np.random.default_rng([seed, 718])
    for tip in tips:
        axis = unit(tip)
        weight = np.linalg.norm(tip)
        east = unit(np.cross(axis, rng.normal(size=3)))
        north = np.cross(axis, east)
        # The closest hull feature stays this vertex while (p - s*a).(a-b) > 0
        # for every other tip b. Bound the worst azimuth in each sector.
        others = tips[np.any(tips != tip, axis=1)]
        radial = weight - others @ axis
        x, y = others @ east, others @ north
        azimuth = np.arctan2(y, x)
        sign = rng.choice([-1, 1])
        for i in range(6):
            local = i % 2
            half = 0.32 if local else 0.70
            angle = i * np.pi / 3
            side = np.cos(angle) * east + np.sin(angle) * north
            gap = np.arccos(np.cos(azimuth - angle))
            across = np.hypot(x, y) * np.cos(np.maximum(gap - half, 0))
            phase = np.arctan2(across, radial)
            limit = np.min(np.arccos(scale * weight * np.cos(phase)) - phase)
            outer = min(0.45, 0.98 * limit)
            inner = outer * (0.67 if local else 0.20)
            # Height in this sector is a strictly monotone radial coordinate.
            cosine = np.cos([inner, outer])
            high, low = (
                1 - np.sqrt(1 + (scale * weight) ** 2 - 2 * scale * weight * cosine)
            ) / scale
            direction = sign if i < 3 else -sign
            yield (
                local,
                axis,
                side,
                half,
                cosine,
                (high + low) / 2,
                direction * (high - low) / 2,
                weight,
            )


def field(lon, z, seed):
    tips = highs(seed)
    hull = ConvexHull(tips)
    scale = 0.85 * 0.5 / np.linalg.norm(tips, axis=1).max()
    r = np.sqrt(1 - z * z)
    xyz = np.column_stack((r * np.cos(lon), r * np.sin(lon), z))
    base = rounded(xyz, hull, 0.5)
    sites, kinds, _ = network(tips, hull)
    levels = rounded(sites, hull, 0.5)
    stages = []
    features = list(patches(tips, scale, seed))
    for stage in range(3):
        if stage:
            pairs, types, heights = [], [], []
            for local, axis, side, half, cosine, mid, span, weight in features:
                if local != stage - 1:
                    continue
                radial = xyz @ axis
                idx = np.flatnonzero((radial < cosine[0]) & (radial > cosine[1]))
                p = xyz[idx]
                u = np.arctan2(p @ np.cross(axis, side), p @ side) / half
                inside = abs(u) < 1
                idx = idx[inside]
                v = (base[idx] - mid) / span
                base[idx] = mid + span * chart(u[inside], v)
                # Invert distance to the tip at the two known stationary radii.
                distance = 1 - scale * (mid + span * RADII)
                c = (1 + (scale * weight) ** 2 - distance**2) / (2 * scale * weight)
                pair = c[:, None] * axis + np.sqrt(1 - c**2)[:, None] * side
                pairs.append(pair)
                types.extend((2 if span > 0 else 0, 1))
                heights.extend(mid + span * chart(0, RADII))
            sites = np.vstack((sites, *pairs))
            kinds = np.append(kinds, types)
            levels = np.append(levels, heights)
        counts = np.bincount(kinds)
        status = f"Seed {seed}   |   {counts[2]} highs   |   {counts[0]} lows   |   {counts[1]} passes"
        stages.append(
            (
                elevation(base, 5),
                np.arctan2(sites[:, 1], sites[:, 0]),
                sites[:, 2],
                elevation(levels, 5),
                kinds,
                status,
            )
        )
    return stages.__getitem__


if __name__ == "__main__":
    for seed in SEEDS:
        _, lon, z, *_ = field(np.empty(0), np.empty(0), seed)(2)
        sample = field(lon, z, seed)
        for stage in range(3):
            actual, _, _, expected, kinds, status = sample(stage)
            np.testing.assert_allclose(
                actual[: len(expected)], expected, atol=1e-7, rtol=0
            )
            assert np.sum(kinds != 1) - np.sum(kinds == 1) == 2
            if stage:
                delta = actual - previous
                assert delta.min() < -100 and delta.max() > 100
                np.testing.assert_array_equal(actual[:end], previous[:end])
            end = len(expected)
            previous = actual
            print(status)
