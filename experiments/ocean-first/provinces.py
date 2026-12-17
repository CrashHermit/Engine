"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py --provinces"""

import numpy as np

from constructive import material
from insertion import profile

SEEDS = (17, 42, 93)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def provinces(seed):
    # Pack large patches first. In (longitude, sin latitude), compensate for
    # east-west compression so high-latitude provinces remain broad.
    rng = np.random.default_rng(seed)
    patches = []
    for radius in np.geomspace(0.76, 0.125, 190):
        lon, z = rng.uniform(-np.pi, np.pi), rng.uniform(-0.96, 0.96)
        aspect = rng.uniform(0.86, 1.18) / np.sqrt(1 - z * z)
        width, scale = radius * aspect, radius / aspect
        if abs(z) + scale >= 0.99 or width >= 1.45:
            continue
        # Separating axis along the center displacement, including seam copies.
        for x, y, w, s, *_ in patches:
            dx, dy = wrap(lon - x), z - y
            if dx * dx + dy * dy < np.hypot(dx * w, dy * s) + np.hypot(
                dx * width, dy * scale
            ):
                break
        else:
            sign = 1 if rng.random() < 0.67 else -1
            gain = rng.uniform(22, 38) / np.sqrt(scale)
            patches.append((lon, z, width, scale, sign, gain))
    return np.array(patches).T


def elevation(g):
    # A broad submerged background and saturating crustal thickening. Strictly
    # increasing, so neither the extrema nor the order of passes changes.
    return material(2 / np.pi * np.arctan(0.27 * g))


def stationary_radii(gain):
    # Solve r(1-r)^2=1/(8*gain) by the triple-angle identity. The third root
    # is outside the patch.
    angle = np.arccos(27 / (16 * gain) - 1) / 3
    return 2 / 3 * (1 + np.cos(angle[:, None] + np.array([2, -2]) * np.pi / 3))


def construction(patches):
    lon, z, _, scale, sign, gain = patches
    r = stationary_radii(gain)
    offset = (sign * scale)[:, None]
    levels = z[:, None] + offset * r
    g = levels + offset * gain[:, None] * profile(r)
    kinds = np.column_stack((1 + sign, np.ones_like(sign))).astype(int)
    local = 2 + 2 * np.arange(len(z))
    links = np.column_stack((local, local + 1, (sign > 0).astype(int)))
    return (
        np.r_[0, 0, np.repeat(lon, 2)],
        np.r_[-1, 1, levels.ravel()],
        elevation(np.r_[-1, 1, g.ravel()]),
        np.r_[0, 2, kinds.ravel()],
        links,
    )


def sample(lon, z, patches):
    g = z.copy()
    for x, y, w, s, sign, gain in patches.T:
        idx = np.flatnonzero(abs(z - y) < s)
        r = np.hypot(wrap(lon[idx] - x) / w, (z[idx] - y) / s)
        inside = r < 1
        g[idx[inside]] += sign * s * gain * profile(r[inside])
    return elevation(g)


def field(lon, z):
    def show(step):
        seed = SEEDS[step]
        patches = provinces(seed)
        angles, levels, h, kinds, links = construction(patches)
        local, passes, _ = links.T
        islands = np.count_nonzero((h[local] > 0) & (h[passes] <= 0))
        lows = np.count_nonzero((h[local] < 0) & (h[passes] >= 0))
        status = f"Seed {seed}   |   {len(links)} provinces   |   {islands} islands   |   {lows} isolated lows below 0 m"
        return sample(lon, z, patches), angles, levels, h, kinds, status

    return show


if __name__ == "__main__":
    for seed in SEEDS:
        patches = provinces(seed)
        lon, z, h, kinds, links = construction(patches)
        np.testing.assert_allclose(sample(lon, z, patches), h, rtol=0, atol=1e-8)
        local, passes, poles = links.T
        assert np.all((h[local] - h[passes]) * (2 * poles - 1) > 0)
        assert np.all((h[passes] > h[0]) & (h[passes] < h[1])) and h[1] < 0
        assert np.sum(kinds != 1) - np.sum(kinds == 1) == 2
        d = 1e-5

        def at(a, b):
            return sample(lon[2:] + a * d, z[2:] + b * d, patches)

        xx = at(1, 0) + at(-1, 0) - 2 * h[2:]
        yy = at(0, 1) + at(0, -1) - 2 * h[2:]
        np.testing.assert_array_equal(
            np.where(xx * yy < 0, 1, np.where(xx > 0, 0, 2)), kinds[2:]
        )
        print(field(lon, z)(SEEDS.index(seed))[-1])
