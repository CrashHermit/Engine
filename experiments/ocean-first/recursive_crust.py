"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py --recursive"""

import numpy as np

from constructive import GAIN, RADII, material
from insertion import profile

CENTERS = np.array([0.58, -0.12, 0.45, -0.22])
SCALES = np.array([0.38, 0.52, 0.44, 0.56])
SIGNS = np.array([-1, 1, -1, 1])
ARC = 2 * np.pi / len(CENTERS)
WIDTH = 0.46 * ARC
DEPTH = 3
# Child supports lie between the parent pass and summit in oriented height.
SPAN, BASE, SCALE = 0.14, 1.16, 0.25


def bump(v):
    return GAIN * profile(np.abs(v))


def chart(u, v):
    return v + bump(v) * np.cos(np.pi * u / 2) ** 2


# Negative flank reverses the slope coordinate. Keep its entire relief
# above the parent's pass, even at the new inward-facing extremum.
REVERSE = -0.20
INSET = 1.225


def reshape(u, v, root, level, strength):
    # Rotate inside an offset ellipse on each flank. Normalized radius is
    # invariant, so negating the angle exactly undoes the deformation.
    side = np.where(u < 0, -1, 1)
    phase = 2.4 * root + 1.7 * level + side
    center = 0.45 + 0.04 * np.sin(phase)
    width = 0.39
    length = 0.63 + 0.16 * np.cos(phase)
    offset = 0.14 * np.cos(phase + 1)
    x, y = (abs(u) - center) / width, (v - offset) / length
    radius2 = x * x + y * y
    angle = (
        strength * (1.7 + 0.6 * np.sin(phase)) * side * np.maximum(0, 1 - radius2) ** 3
    )
    c, s = np.cos(angle), np.sin(angle)
    return side * (center + width * (c * x - s * y)), offset + length * (s * x + c * y)


def layers(lon, z, mixed=False, strength=0):
    # The child chart uses the parent's actual modified height as its slope.
    sector = np.rint(lon / ARC).astype(int)
    i = sector % len(CENTERS)
    u = (lon - sector * ARC) / WIDTH
    v = (z - CENTERS[i]) / (SIGNS[i] * SCALES[i])
    index = np.flatnonzero((abs(u) < 1) & (abs(v) < 1))
    u, v = u[index], v[index]
    scale = SIGNS[i[index]] * SCALES[i[index]]
    for level in range(DEPTH):
        original = v
        if strength:
            u, v = reshape(u, v, i[index], level, strength)
        f = chart(u, v)
        yield index, scale * (f - original)
        if level + 1 == DEPTH:
            break
        reverse = mixed & (u < 0)
        factor = np.where(reverse, REVERSE, SCALE)
        a, b = v / SPAN, (f - np.where(reverse, INSET, BASE)) / factor
        inside = (abs(a) < 1) & (abs(b) < 1)
        index, u, v = index[inside], a[inside], b[inside]
        scale = scale[inside] * factor[inside]


def construction(mixed=False, strength=0):
    # IDs 0,1 are the poles. Parent identifies the host branch, not the
    # downhill destination: a basin can attach to a summit's flank.
    lon, z, g, kinds, links = [0, 0], [-1, 1], [-1, 1], [0, 2], []
    parents = {(i, 0): int(sign > 0) for i, sign in enumerate(SIGNS)}
    for level in range(DEPTH):
        children = {}
        for i, sign in enumerate(SIGNS):
            for path in range(2**level):
                local = len(g)
                children[i, path] = local
                links.append((local, local + 1, parents[i, path // 2]))
                u, v = np.zeros(2), RADII
                f = chart(u, v)
                direction = sign
                for bit in range(level):
                    side = 1 if path & (1 << bit) else -1
                    base, factor = BASE, SCALE
                    if mixed and side < 0:
                        base, factor = INSET, REVERSE
                        direction = -direction
                    y = SPAN * u
                    weight = (base + factor * v - y) / bump(y)
                    u, v = side * 2 / np.pi * np.arccos(np.sqrt(weight)), y
                    f = base + factor * f
                    if strength:
                        u, v = reshape(u, v, i, level - bit - 1, -strength)
                lon.extend(i * ARC + WIDTH * u)
                z.extend(CENTERS[i] + sign * SCALES[i] * v)
                g.extend(CENTERS[i] + sign * SCALES[i] * f)
                kinds.extend((1 + direction, 1))
        parents = children
    return (
        np.array(lon),
        np.array(z),
        material(np.array(g)),
        np.array(kinds),
        np.array(links),
    )


def contour_edges(h, links):
    # Each branch runs from its pass to its extremum, split at child passes.
    branches = {0: [0, 1]}
    for local, saddle, parent in links:
        branches[local] = [local, saddle]
        branches[parent if parent > 1 else 0].append(saddle)
    for branch in branches.values():
        branch.sort(key=h.__getitem__)
        yield from zip(branch, branch[1:])


def field(lon, z, mixed=False, strength=0):
    patches = list(layers(lon, z, mixed, strength))
    angles, latitudes, h, kinds, links = construction(mixed, strength)

    def sample(step):
        g = z.copy()
        for index, delta in patches[:step]:
            g[index] += delta
        count = len(CENTERS) * (2**step - 1)
        end = 2 + 2 * count
        # Each side of the datum is a forest: components = vertices - edges.
        # Exclude the two polar background components from the displayed counts.
        low, high = np.array(list(contour_edges(h, links[:count]))).T
        lows = np.count_nonzero(h[:end] < 0) - np.count_nonzero(h[high] < 0) - 1
        islands = np.count_nonzero(h[:end] > 0) - np.count_nonzero(h[low] > 0) - 1
        status = f"Depth {step}   |   {count} pairs   |   {lows} isolated lows below 0 m   |   {islands} islands above 0 m"
        return material(g), angles[:end], latitudes[:end], h[:end], kinds[:end], status

    return sample


def verify(mixed, strength=0):
    top, spill = chart(0, RADII)
    assert np.all(abs(CENTERS) + SCALES < 1)
    assert SPAN < BASE - SCALE and BASE + SCALE < bump(SPAN) - SPAN
    assert spill < BASE - SCALE and BASE + SCALE * top < top
    assert SPAN < INSET + REVERSE and INSET - REVERSE < bump(SPAN) - SPAN
    assert spill < INSET + REVERSE * top < INSET + REVERSE * spill < top
    lon, z, h, kinds, links = construction(mixed, strength)
    sample = field(lon, z, mixed, strength)
    if strength:
        old_lon, old_z, *baseline = construction(mixed)
        for original, current in zip(baseline, (h, kinds, links), strict=True):
            np.testing.assert_array_equal(original, current)
        assert np.all(np.hypot(lon[10:] - old_lon[10:], z[10:] - old_z[10:]) > 1e-6)
        np.testing.assert_allclose(lon[:10], old_lon[:10])
        np.testing.assert_allclose(z[:10], old_z[:10])
    for step in range(DEPTH + 1):
        values, _, _, expected, types, status = sample(step)
        np.testing.assert_allclose(values[: len(expected)], expected, atol=1e-8, rtol=0)
        assert np.sum(types != 1) - np.sum(types == 1) == 2
        print(status)
    for local, saddle, parent in links:
        sign = kinds[local] - 1
        assert kinds[saddle] == 1 and sign * (h[local] - h[saddle]) > 0
        if parent > 1:
            low, high = sorted(h[parent : parent + 2])
            assert low < h[local] < high and low < h[saddle] < high
    edges = np.array(list(contour_edges(h, links)))
    np.testing.assert_array_equal(
        np.bincount(edges.ravel()), np.where(kinds == 1, 3, 1)
    )
    # Symmetric siblings in the original trial have equal pass heights.
    assert np.all(h[edges[:, 0]] <= h[edges[:, 1]])
    if mixed:
        local, _, parent = links.T
        assert np.sum(kinds[local] != kinds[parent]) == 12
        assert np.any((kinds[parent] == 2) & (h[local] < 0) & (h[local + 1] > 0))
    # Independent local curvature check in the original spherical coordinates.
    d = 1e-5

    def sample_at(a, b):
        return field(lon[2:] + a * d, z[2:] + b * d, mixed, strength)(DEPTH)[0]

    xx = sample_at(1, 0) + sample_at(-1, 0) - 2 * h[2:]
    yy = sample_at(0, 1) + sample_at(0, -1) - 2 * h[2:]
    xy = (sample_at(1, 1) - sample_at(-1, 1) - sample_at(1, -1) + sample_at(-1, -1)) / 4
    observed = np.where(xx * yy - xy**2 < 0, 1, np.where(xx > 0, 0, 2))
    np.testing.assert_array_equal(observed, kinds[2:])


if __name__ == "__main__":
    verify(False)
    verify(True)
    verify(True, 0.5)
    verify(True, 1)
