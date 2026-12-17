"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py --connected"""

import numpy as np

from insertion import profile
from provinces import SEEDS, elevation, provinces, stationary_radii, wrap


def twist(x, y, turn):
    # Radius is invariant; negate the turn to recover world coordinates.
    angle = turn * (1 - x * x - y * y) ** 3
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


def chains(seed):
    rng = np.random.default_rng(seed + 100)
    for x, y, w, s, sign, gain in provinces(seed).T:
        radius = np.sqrt(w * s)
        n = 1 if sign < 0 or radius < 0.26 else (3 if radius > 0.5 else 2)
        # Alternate highs and passes. Keep the same highs at every slider step.
        knots = np.linspace(-0.55, 0.55, 2 * n - 1) if n > 1 else np.zeros(1)
        peaks = gain * rng.uniform(0.78, 1.12, n)
        thresholds = rng.uniform(0.20, 0.75, n - 1)
        if n > 1:
            peaks = np.maximum(peaks, 3.2 * (2.07 - y) / s)
        yield x, y, w, s, sign, knots, peaks, thresholds, rng.uniform(-1.35, 1.35)


def gains(chain, step):
    _, y, _, s, _, knots, peaks, thresholds, _ = chain
    values = np.zeros(len(knots))
    values[::2] = peaks
    # The pass height crosses the datum at different times along the chain.
    values[1::2] = 1.5 * (2.07 - y) / s * np.exp(0.85 * (step / 10 - thresholds))
    return values


def construction(chains, step):
    lon, z, g, kinds, links = [0, 0], [-1, 1], [-1, 1], [0, 2], []
    for chain in chains:
        x, y, w, s, sign, knots, _, _, turn = chain
        values = gains(chain, step)
        v = stationary_radii(values)
        u = knots[:, None] * np.sqrt(1 - v * v)
        a, b = twist(u, v, -turn)
        start = len(g)
        # At each trough the inner root connects the adjacent highs. Its
        # outer companion is a shallow minimum on the submerged flank.
        for saddle in range(start + 2, start + 2 * len(knots), 4):
            links.append((saddle - 2, saddle, saddle + 2))
        lon.extend((x + w * a).ravel())
        z.extend((y + sign * s * b).ravel())
        g.extend((y + sign * s * (v + values[:, None] * profile(v))).ravel())
        for i in range(len(knots)):
            kinds.extend((1, 0) if i % 2 else (int(1 + sign), 1))
    return (
        np.array(lon),
        np.array(z),
        elevation(np.array(g)),
        np.array(kinds),
        np.array(links, dtype=int).reshape(-1, 3),
    )


def field(lon, z, seed):
    groups = list(chains(seed))
    patches = []
    for chain in groups:
        x, y, w, s, sign, knots, _, _, turn = chain
        idx = np.flatnonzero(abs(z - y) < s)
        a, b = wrap(lon[idx] - x) / w, (z[idx] - y) / (sign * s)
        inside = a * a + b * b < 1
        idx = idx[inside]
        a, v = twist(a[inside], b[inside], turn)
        # Flatten the disk into a rectangle. In these coordinates the field
        # is v + A(u)*profile(|v|), so only knots of A can be stationary.
        u = a / np.sqrt(1 - v * v)
        edges = np.r_[-1, knots, 1]
        j = np.searchsorted(edges, u, side="right") - 1
        t = (u - edges[j]) / (edges[j + 1] - edges[j])
        weight = np.sin(np.pi * t / 2) ** 2
        patches.append((idx, j, weight, y + sign * s * v, sign * s * profile(abs(v))))

    def show(step):
        g = z.copy()
        for chain, (idx, j, weight, base, amp) in zip(groups, patches, strict=True):
            values = np.r_[0, gains(chain, step), 0]
            g[idx] = base + amp * (values[j] + weight * (values[j + 1] - values[j]))
        angles, levels, h, kinds, links = construction(groups, step)
        peaks = np.count_nonzero((kinds == 2) & (h > 0))
        bridges = np.count_nonzero(h[links[:, 1]] > 0)
        status = f"Seed {seed}   |   {peaks} exposed highs   |   {bridges}/{len(links)} land bridges   |   {peaks - bridges} landmasses"
        return elevation(g), angles, levels, h, kinds, status

    return show


if __name__ == "__main__":
    for seed in SEEDS:
        groups = list(chains(seed))
        initial = construction(groups, 0)
        previous = initial[2]
        for step in range(11):
            lon, z, h, kinds, links = construction(groups, step)
            left, passes, right = links.T
            assert np.all(h[passes] < np.minimum(h[left], h[right]))
            assert np.all(h[passes] >= previous[passes])
            assert np.all(h[passes + 1] < 0)
            assert np.all(h[(kinds == 1) & ~np.isin(np.arange(len(h)), passes)] < 0)
            if step in (0, 10):
                assert np.all((h[passes] > 0) == (step == 10))
            previous = h
            for old, new in zip(initial[:3], (lon, z, h), strict=True):
                np.testing.assert_array_equal(old[kinds == 2], new[kinds == 2])
            actual, *_, status = field(lon, z, seed)(step)
            np.testing.assert_allclose(actual, h, atol=1e-8, rtol=0)
            assert np.sum(kinds != 1) - np.sum(kinds == 1) == 2
            if step in (0, 5, 10):
                print(status)
                d = 1e-5

                def at(a, b):
                    return field(lon[2:] + d * a, z[2:] + d * b, seed)(step)[0]

                xx = at(1, 0) + at(-1, 0) - 2 * h[2:]
                yy = at(0, 1) + at(0, -1) - 2 * h[2:]
                xy = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / 4
                np.testing.assert_array_equal(
                    np.where(xx * yy - xy**2 < 0, 1, np.where(xx > 0, 0, 2)), kinds[2:]
                )
