"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py --branching"""

from itertools import combinations

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from constructive import material
from provinces import SEEDS


def unit(x):
    return x / np.linalg.norm(x)


def highs(seed):
    # Each tip grows from an existing high in a random tangent direction.
    # Spacing keeps other slopes below the summit at its own center.
    rng = np.random.default_rng(seed)
    # Jittered tetrahedral starts enclose the origin: every direction has
    # positive support, including the deepest ocean.
    starts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    axis = unit(rng.normal(size=3))
    starts -= 2 * (starts @ axis)[:, None] * axis
    centers = []
    for group, (root, size) in enumerate(zip(starts, (10, 7, 5, 3), strict=True)):
        start = len(centers)
        centers.append(unit(root + 0.13 * unit(rng.normal(size=3))))
        for _ in range(120):
            if len(centers) == start + size:
                break
            parent = centers[rng.integers(start, len(centers))]
            angle = rng.uniform(0.42, 0.66)
            point = np.cos(angle) * parent + np.sin(angle) * unit(
                np.cross(parent, rng.normal(size=3))
            )
            if np.any(starts[group + 1 :] @ point > np.cos(0.99)):
                continue
            if all(
                point @ other < np.cos(0.39 if i >= start else 0.85)
                for i, other in enumerate(centers)
            ):
                centers.append(point)
    radii = rng.uniform(0.245, 0.365, len(centers))
    return np.array(centers) / np.cos(radii[:, None])


def multiscale_highs(seed, depth):
    tips = list(highs(seed))
    rng = np.random.default_rng([seed, 831])
    parents = tips.copy()
    for spacing in (0.24, 0.105)[:depth]:
        children = []
        for parent in parents:
            if rng.random() < 0.25:
                continue
            center = unit(parent)
            tangent = unit(np.cross(center, rng.normal(size=3)))
            for sign in (-1, 1):
                angle = spacing * rng.uniform(0.8, 1.25)
                direction = sign * tangent + 0.35 * unit(rng.normal(size=3))
                direction = unit(direction - center * (direction @ center))
                p = np.cos(angle) * center + np.sin(angle) * direction
                # Every old summit must still win at its center, and the
                # child must win at its own. These bound its radial weight.
                old = np.asarray(tips)
                weights = np.linalg.norm(old, axis=1)
                cosine = (old @ p) / weights
                if cosine.max() > np.cos(0.72 * spacing):
                    continue
                lower = np.max(weights * cosine)
                facing = cosine > 0
                upper = np.min(weights[facing] / cosine[facing])
                if lower >= upper:
                    continue
                child = p * (lower + rng.uniform(0.12, 0.65) * (upper - lower))
                children.append(child)
                tips.append(child)
        parents = children
    return np.asarray(tips)


def network(slopes, hull=None):
    # H(p) = max_i slope_i . p. Two slopes tie on a great circle. Its
    # highest point is the normalized projection onto the tie plane.
    points = list(slopes / np.linalg.norm(slopes, axis=1)[:, None])
    kinds = [2] * len(points)
    links = []
    for i, j in combinations(range(len(slopes)), 2):
        a, b = slopes[[i, j]]
        d = b - a
        t = -(a @ d) / (d @ d)
        if not 0 < t < 1:
            continue
        p = unit(a + t * d)
        if np.max(slopes @ p) <= a @ p + 1e-12:
            links.append((i, len(points), j))
            points.append(p)
            kinds.append(1)
    # At a three-way tie the projected gradients must surround zero.
    # The plane's perpendicular foot must lie inside the triangle.
    if hull is None:
        hull = ConvexHull(slopes)
    for i, j, k in hull.simplices:
        a, b, c = slopes[[i, j, k]]
        normal = np.cross(b - a, c - a)
        if (
            min(
                np.cross(a, b) @ normal,
                np.cross(b, c) @ normal,
                np.cross(c, a) @ normal,
            )
            <= 0
        ):
            continue
        p = unit(normal)
        if a @ p < 0:
            p = -p
        if np.max(slopes @ p) <= a @ p + 1e-12:
            points.append(p)
            kinds.append(0)
    return np.array(points), np.array(kinds), np.array(links)


def components(n, links, values):
    labels = np.arange(n)
    for a, saddle, b in links:
        if values[saddle] > 0:
            labels[labels == labels[b]] = labels[a]
    return len(np.unique(labels[values[:n] > 0]))


def surface(xyz, slopes):
    result = xyz @ slopes[0]
    for slope in slopes[1:]:
        np.maximum(result, xyz @ slope, out=result)
    return result


def rounded(xyz, hull, amount):
    """Distance to the scaled hull of the highs, not a terrain mesh."""
    if amount == 0:
        return surface(xyz, hull.points)
    scale = 0.85 * amount / np.linalg.norm(hull.points, axis=1).max()
    tips = scale * hull.points
    # Start with the closest vertex. Only a visible face whose plane is
    # closer can improve the distance, either inside it or along its edges.
    best = cKDTree(tips).query(xyz)[0]
    for face, plane in zip(hull.simplices, hull.equations, strict=True):
        distance = xyz @ plane[:3] + scale * plane[3]
        idx = np.flatnonzero((distance > 0) & (distance < best))
        if not idx.size:
            continue
        p = xyz[idx]
        a, b, c = tips[face]
        normal = np.cross(b - a, c - a)
        inside = np.ones(len(idx), dtype=bool)
        closest = best[idx]
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            delta = p - start
            outside = delta @ np.cross(normal, edge) < 0
            inside &= ~outside
            d = delta[outside]
            t = np.clip((d @ edge) / (edge @ edge), 0, 1)
            closest[outside] = np.minimum(
                closest[outside], np.linalg.norm(d - t[:, None] * edge, axis=1)
            )
        best[idx] = np.where(inside, distance[idx], closest)
    return (1 - best) / scale


def elevation(raw, step):
    # A monotone shift in buoyancy broadens the exposed shoulders together.
    return material(2 / np.pi * np.arctan(0.56 + 19 * (raw - 1) + 0.105 * (step - 5)))


def field(lon, z, seed, overlay=None, smooth=False, depth=0):
    slopes = multiscale_highs(seed, depth) if depth else highs(seed)
    hull = ConvexHull(slopes)
    points, kinds, links = network(slopes, hull)
    angles = np.arctan2(points[:, 1], points[:, 0])
    levels = surface(points, slopes)
    if overlay is not None:
        ends = points[links[:, [0, 2]]].reshape(-1, 3)
        passes = np.repeat(points[links[:, 1]], 2, axis=0)
        paths = (
            ends[:, None, :]
            + np.linspace(0, 1, 64)[None, :, None] * (passes - ends)[:, None, :]
        )
        paths /= np.linalg.norm(paths, axis=2, keepdims=True)
        xyz = paths.reshape(-1, 3)
        overlay["angles"] = np.arctan2(xyz[:, 1], xyz[:, 0])
        overlay["z"] = xyz[:, 2]
        if not smooth:
            overlay["raw"] = surface(xyz, slopes)
        overlay["saddles"] = np.repeat(links[:, 1], 2)
    r = np.sqrt(1 - z * z)
    positions = np.column_stack((r * np.cos(lon), r * np.sin(lon), z))
    baseline = None if smooth else surface(positions, slopes)

    def show(step):
        if smooth:
            raw = rounded(positions, hull, step / 10)
            if overlay is not None:
                overlay["raw"] = rounded(xyz, hull, step / 10)
            step = 5
        else:
            raw = baseline
        h = elevation(levels, step)
        count = components(len(slopes), links, h)
        dry = links[h[links[:, 1]] > 0]
        forks = np.count_nonzero(np.bincount(dry[:, [0, 2]].ravel()) >= 3)
        status = f"Seed {seed}   |   {len(slopes)} highs   |   {len(dry)} exposed passes   |   {forks} junctions   |   {count} landmasses"
        return elevation(raw, step), angles, points[:, 2], h, kinds, status

    return show


if __name__ == "__main__":
    for seed in SEEDS:
        slopes = highs(seed)
        points, kinds, links = network(slopes)
        n = len(slopes)
        raw = surface(points, slopes)
        assert np.all(raw > 0)
        hull = ConvexHull(slopes)
        for amount in (0.1, 0.5, 1):
            np.testing.assert_allclose(
                rounded(points, hull, amount), raw, atol=1e-12, rtol=0
            )
            tangent = np.cross(points, [1, 0, 0])
            tangent /= np.linalg.norm(tangent, axis=1)[:, None]
            for direction in (tangent, np.cross(points, tangent)):
                offset = 1e-6 * direction
                for sign in (-1, 1):
                    nearby = (points + sign * offset) / np.sqrt(1 + 1e-12)
                    np.testing.assert_allclose(
                        rounded(nearby, hull, amount), raw, atol=1e-10, rtol=0
                    )
        assert np.sum(kinds != 1) - np.sum(kinds == 1) == 2
        np.testing.assert_allclose(raw[:n], np.linalg.norm(slopes, axis=1))
        for a, s, b in links:
            np.testing.assert_allclose(slopes[[a, b]] @ points[s], raw[s], atol=1e-12)
            assert raw[s] < min(raw[a], raw[b])
        assert np.bincount(links[:, [0, 2]].ravel()).max() >= 3
        previous = slopes
        for depth in (1, 2):
            tips = multiscale_highs(seed, depth)
            np.testing.assert_array_equal(tips[: len(previous)], previous)
            sites, types, edges = network(tips)
            assert np.sum(types != 1) - len(edges) == 2
            levels = rounded(sites, ConvexHull(tips), 0.5)
            np.testing.assert_allclose(levels, surface(sites, tips), atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                levels[: len(tips)], np.linalg.norm(tips, axis=1)
            )
            previous = tips
        show = field(np.arctan2(points[:, 1], points[:, 0]), points[:, 2], seed)
        for step in (0, 5, 10):
            actual, _, _, h, _, status = show(step)
            np.testing.assert_allclose(actual, h, atol=1e-8)
            print(status)
