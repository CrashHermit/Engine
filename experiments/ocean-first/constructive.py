"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py --constructive"""

import numpy as np

from insertion import profile
from properties import height

# Each disjoint longitude strip opens directly onto the polar background.
CENTERS = np.array([0.60, 0.03, 0.51, -0.16, 0.65, 0.12, 0.31, -0.25, 0.57, -0.04])
SCALES = np.array([0.28, 0.36, 0.33, 0.40, 0.24, 0.32, 0.38, 0.36, 0.29, 0.42])
COUNT = len(CENTERS)
ARC = 2 * np.pi / COUNT
SIGNS = np.where(np.arange(COUNT) % 2, 1, -1)
# 1 - 8*gain*r*(1-r)^2 factors with roots (5 +/- sqrt(21))/8 and 3/4.
GAIN = 8 / 3
RADII = np.array([(5 - np.sqrt(21)) / 8, 0.75])


def material(g):
    thickness = 25 + 18 * g
    density = 3020 - 8 * (thickness - 7)
    return height(thickness, density)


def patches(lon, z):
    sector = np.rint(lon / ARC).astype(int)
    i = sector % COUNT
    u = (lon / ARC - sector) / 0.46
    v = (z - CENTERS[i]) / SCALES[i]
    delta = SIGNS[i] * SCALES[i] * GAIN * profile(np.minimum(np.hypot(u, v), 1))
    return i, delta


def construction():
    # IDs 0 and 1 are the south minimum and north summit. Each subsequent
    # pair is an extremum and its pass. A pass joins it to the same-side pole.
    offsets = (SIGNS * SCALES)[:, None]
    z = CENTERS[:, None] + offsets * RADII
    g = z + offsets * GAIN * profile(RADII)
    lon = np.repeat(ARC * np.arange(COUNT), 2)
    kinds = np.column_stack((1 + SIGNS, np.ones(COUNT, dtype=int)))
    local = 2 + 2 * np.arange(COUNT)
    links = np.column_stack((local, local + 1, (SIGNS > 0).astype(int)))
    return (
        np.r_[0, 0, lon],
        np.r_[-1, 1, z.ravel()],
        material(np.r_[-1, 1, g.ravel()]),
        np.r_[0, 2, kinds.ravel()],
        links,
    )


def field(lon, z):
    sector, delta = patches(lon, z)
    angles, latitudes, h, kinds, links = construction()

    def sample(step):
        end = 2 + 2 * step
        local, passes, poles = links[:step].T
        isolated = (poles == 0) & (h[local] < 0) & (h[passes] >= 0)
        islands = (poles == 1) & (h[local] > 0) & (h[passes] <= 0)
        status = f"{step} insertions   |   {step} passes   |   {isolated.sum()} isolated lows below 0 m   |   {islands.sum()} islands above 0 m"
        elevation = material(z + np.where(sector < step, delta, 0))
        return elevation, angles[:end], latitudes[:end], h[:end], kinds[:end], status

    return sample


if __name__ == "__main__":
    assert np.all(abs(CENTERS) + SCALES < 1)
    np.testing.assert_allclose(8 * GAIN * RADII * (1 - RADII) ** 2, 1)
    lon, z, h, kinds, links = construction()
    sample = field(lon, z)
    for step in range(COUNT + 1):
        values, _, _, expected, types, status = sample(step)
        np.testing.assert_allclose(values[: len(expected)], expected, atol=1e-9)
        assert np.sum(types != 1) - np.sum(types == 1) == 2
        print(status)
    for local, saddle, pole in links:
        sign = 2 * pole - 1
        assert sign * h[pole] > sign * h[local] > sign * h[saddle]
        assert kinds[local] == kinds[pole] and kinds[saddle] == 1
        for i in (local, saddle):
            d = 0.001
            zz = z[i] + np.array([d, -d, 0, 0])
            _, delta = patches(lon[i] + np.array([0, 0, d, -d]), zz)
            changes = sign * (material(zz + delta) - h[i])
            assert np.all(changes[2:] < 0)
            assert np.all(changes[:2] < 0) if i == local else np.all(changes[:2] > 0)
