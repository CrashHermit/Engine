"""Run: uv run --with pillow --with shapely python experiments/ocean-first/network-relief.py"""

from pathlib import Path

import numpy as np
import shapely as shp
from numba import njit
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from network import grow, reaches, smooth
from region import BASIN_SIZE, BASIN_Y, SHORE, Region, colors


RADIUS = 7.0  # km in regional coordinates
TILE = 2.0


def assign_beds(region, seed):
    points, parent, owner, count, active = grow(region, seed)
    chains = list(reaches(points, parent, active))
    curves = list(smooth(region, points, chains))
    # Each junction belongs to the downstream reach for height assignment.
    # Upstream support increases downstream (ties only at a mouth).
    heights = np.full(len(points), np.nan)
    heights[: len(region.passes)] = 0
    segments = []
    for i in np.argsort([-count[chain[0]] for chain in chains]):
        ids, line = chains[i], curves[i]
        delta = np.diff(line, axis=0)
        length = np.linalg.norm(delta, axis=1)
        inland = 1 - (line[:-1, 1] + line[1:, 1]) / (2 * SHORE)
        # Round corners change arc length. Transfer the increasing support of
        # intermediate sites to the new arc instead of using headwater grade
        # all the way to the next junction. Exclude other arms at that junction.
        original = np.linalg.norm(np.diff(points[ids], axis=0), axis=1)
        arc = np.cumsum(length)
        support = np.interp(
            (arc - length / 2) / arc[-1],
            np.r_[0, np.cumsum(original[:-1])] / original.sum(),
            count[ids[:-1]],
        )
        grade = 2.5 + 76 * inland**2 * (22 / support) ** 0.42
        assert np.isfinite(heights[ids[-1]])
        z = heights[ids[-1]] + np.r_[np.cumsum((length * grade)[::-1])[::-1], 0]
        heights[ids[0]] = z[0]
        segments.append(
            np.column_stack(
                (line[:-1], delta, 1 / length**2, z[:-1], np.diff(z), length)
            )
        )
    starts = [chain[0] for chain in chains]
    return np.vstack(segments), curves, count[starts], owner[starts]


@njit
def interpolate(u, d, h, segments, offsets, indices, width, x0, basins):
    # Inverse-distance interpolation of projected segment heights. The compact
    # weights vanish at the search boundary and become singular at the bed.
    for i in range(len(h)):
        x, y = u[i], d[i]
        if y <= 0 or y >= SHORE:
            continue
        col = int(np.floor((x - x0) / TILE))
        if col < 0 or col >= width:
            continue
        edge = min(y, SHORE - y)
        for center in basins:
            edge = min(
                edge,
                BASIN_SIZE
                * (np.hypot((x - center) / 9, (y - BASIN_Y) / BASIN_SIZE) - 1),
            )
        if edge <= 0:
            continue
        cell = int(y / TILE) * width + col
        nearest = RADIUS**2
        total = first = second = 0.0
        for j in range(offsets[cell], offsets[cell + 1]):
            s = segments[indices[j]]
            a, b = x - s[0], y - s[1]
            t = min(1.0, max(0.0, (a * s[2] + b * s[3]) * s[4]))
            r2 = (a - t * s[2]) ** 2 + (b - t * s[3]) ** 2
            if r2 >= RADIUS**2:
                continue
            z = s[5] + t * s[6]
            if r2 < 1e-24:
                h[i] = z
                nearest = 0.0
                break
            nearest = min(nearest, r2)
            # Cap effective length near a long segment so splitting it into
            # short pieces does not give a rounded bend excessive influence.
            w = min(1.0, s[7] / np.sqrt(r2)) * (1 - r2 / RADIUS**2) ** 3 / (r2 * r2)
            total += w
            first += w * z
            second += w * z * z
        if nearest == 0.0 or total == 0.0:
            continue
        r = np.sqrt(nearest)
        mean = first / total
        spread = np.sqrt(max(0.0, second / total - mean**2))
        # Rise toward the divide; lift the shoulder where adjacent valleys
        # have different bed heights. Keep original ground on protected edges.
        slope = 24 + 315 * (1 - y / SHORE) ** 1.7
        value = mean + slope * r + 0.85 * spread
        a = min(1.0, (RADIUS - r) / (0.55 * RADIUS), edge / r)
        h[i] += a * a * (3 - 2 * a) * (value - h[i])


class Relief:
    def __init__(self, seed):
        self.region = Region(seed)
        self.segments, self.curves, self.support, self.owner = assign_beds(
            self.region, seed
        )
        mid = self.segments[:, :2] + self.segments[:, 2:4] / 2
        self.x0 = mid[:, 0].min() - RADIUS - 5
        self.width = int(np.ceil((mid[:, 0].max() + RADIUS + 5 - self.x0) / TILE))
        rows = int(np.ceil(SHORE / TILE))
        centers = (
            np.indices((rows, self.width))[::-1].reshape(2, -1).T + 0.5
        ) * TILE + [self.x0, 0]
        # Conservative tile lists only accelerate queries. Pixels never drive
        # reach placement, height assignment, or connectivity.
        radius = RADIUS + np.max(self.segments[:, 7]) / 2 + TILE / np.sqrt(2)
        groups = cKDTree(mid).query_ball_point(centers, radius, return_sorted=True)
        self.indices = np.concatenate(groups).astype(np.int32)
        self.offsets = np.r_[0, np.cumsum([len(g) for g in groups])]

    def ground(self, u, d):
        u, d = np.broadcast_arrays(u, d)
        # Do not extrapolate the crest spline beyond its outer anchors.
        h, lake = self.region.ground(
            np.clip(u, self.region.crest.x[0], self.region.crest.x[-1]), d
        )
        values = np.asarray(h).reshape(-1)
        interpolate(
            u.ravel(),
            d.ravel(),
            values,
            self.segments,
            self.offsets,
            self.indices,
            self.width,
            self.x0,
            self.region.basins,
        )
        return values.reshape(u.shape), lake

    def sample(self, x, y):
        return self.ground(*self.region.coordinates(x, y))


def divides(field):
    # Probe the shortest gap from each reach to a reach of a different outlet.
    lines = np.array([shp.LineString(c) for c in field.curves])
    pairs = set()
    for outlet in np.unique(field.owner):
        same = np.flatnonzero(field.owner == outlet)
        other = np.flatnonzero(field.owner != outlet)
        nearest = other[shp.STRtree(lines[other]).nearest(lines[same])]
        pairs.update(tuple(sorted(pair)) for pair in zip(same, nearest, strict=True))
    a, b = np.array(sorted(pairs)).T
    gap = shp.get_coordinates(shp.shortest_line(lines[a], lines[b])).reshape(-1, 2, 2)
    # Both reaches influence the transect wherever their support bands overlap.
    gap = gap[shp.distance(lines[a], lines[b]) < 2 * RADIUS]
    cross = gap[:, :1] + np.linspace(0, 1, 33)[None, :, None] * (
        gap[:, 1:] - gap[:, :1]
    )
    h = field.ground(cross[:, :, 0], cross[:, :, 1])[0]
    higher = h[:, 1:-1].max(axis=1) > np.maximum(h[:, 0], h[:, -1])
    print("cross-outlet gaps with higher ground", higher.sum(), len(higher))


def check(field):
    s = field.segments
    t = np.linspace(0, 1, 5)
    u = s[:, 0, None] + s[:, 2, None] * t
    d = s[:, 1, None] + s[:, 3, None] * t
    bed = field.sample(*field.region.world(u, d))[0]
    expected = s[:, 5, None] + s[:, 6, None] * t
    error = np.max(abs(bed - expected))
    assert error < 1e-5, error
    assert np.all(np.diff(bed, axis=1) < 0)
    assert np.allclose(
        field.ground(u[::100, 2], d[::100, 2])[0], bed[::100, 2], rtol=0, atol=1e-5
    )
    assert abs(field.ground(u[0, 2], d[0, 2])[0] - bed[0, 2]) < 1e-5
    for anchors in (field.region.peaks, field.region.passes):
        assert np.allclose(field.ground(anchors, 0)[0], field.region.crest(anchors))
    # The tile index must not create seams when a query crosses a tile edge.
    boundaries = field.x0 + TILE * np.arange(1, field.width)
    along = np.linspace(0, SHORE, 40)[:, None]
    left = field.ground(boundaries - 1e-8, along)[0]
    right = field.ground(boundaries + 1e-8, along)[0]
    assert np.max(abs(left - right)) < 0.01
    across = np.arange(TILE, SHORE, TILE)[:, None]
    south = field.ground(boundaries, across + 1e-8)[0]
    north = field.ground(boundaries, across - 1e-8)[0]
    assert np.max(abs(south - north)) < 0.01
    assert np.max(abs(field.ground(field.region.passes, SHORE)[0])) < 1e-8
    for center in field.region.basins:
        transect = np.linspace(BASIN_Y - BASIN_SIZE, BASIN_Y + BASIN_SIZE, 101)
        assert np.array_equal(
            field.ground(center, transect)[0], field.region.ground(center, transect)[0]
        )
    # Sample actual banks normal to each sufficiently long segment, not the
    # interpolation weights or the channel overlay. Count failures honestly.
    eligible = (s[:, 7] > 0.75) & (d[:, 2] < SHORE - 1)
    x, y = field.region.world(u[eligible, 2], d[eligible, 2])
    x0, y0 = field.region.world(u[eligible, 1], d[eligible, 1])
    x1, y1 = field.region.world(u[eligible, 3], d[eligible, 3])
    scale = 0.375 / np.hypot(x1 - x0, y1 - y0)
    dx, dy = (y1 - y0) * scale, (x0 - x1) * scale
    low = np.minimum(field.sample(x + dx, y + dy)[0], field.sample(x - dx, y - dy)[0])
    raised = low > bed[eligible, 2]
    print(
        "reaches",
        len(field.curves),
        "segments",
        len(s),
        "max bed error",
        error,
        "banks",
        raised.sum(),
        len(raised),
        "max bed",
        bed.max(),
    )


def render(field):
    step = 0.16
    west, north = -30, -23
    x = np.arange(west, 290, step)[None, :]
    y = np.arange(north, 113, step)[:, None]
    h, lake = field.sample(x, y)
    print("height range", h.min(), h.max())
    rgb = colors(h, lake, step)
    # Looking inland from the sea with exaggerated relief. Use the same
    # field samples, including the channels, before applying linework.
    rows = np.rint(186 + (y - north) * 2.7 - np.maximum(h, 0) * 0.04).astype(int)
    cols = np.arange(h.shape[1])
    front = np.full((554, len(cols)), -1, dtype=np.int32)
    assert rows.min() >= 0 and rows.max() < len(front)
    np.maximum.at(front, (rows, cols), np.arange(len(rows))[:, None])
    np.maximum.accumulate(front, axis=0, out=front)
    view = rgb[front, cols]
    view[front < 0] = [206, 221, 227]
    Image.fromarray(view).resize((1280, 355), Image.Resampling.LANCZOS).save(
        Path(__file__).with_name("network-oblique.png")
    )
    image = Image.fromarray(rgb)
    for name in ("network-ground", "network-rivers"):
        if name == "network-rivers":
            draw = ImageDraw.Draw(image)
            for k in np.argsort(field.support):
                line = field.curves[k]
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                samples = np.union1d(arc, np.arange(0, arc[-1], 0.1))
                xx, yy = field.region.world(
                    *(np.interp(samples, arc, c) for c in line.T)
                )
                draw.line(
                    list(zip((xx - west) / step, (yy - north) / step, strict=True)),
                    fill="#4086ac",
                    width=round(0.78 * field.support[k] ** 0.25),
                    joint="curve",
                )
        image.resize((1280, 544), Image.Resampling.LANCZOS).save(
            Path(__file__).with_name(name + ".png")
        )


if __name__ == "__main__":
    for seed in (7, 42, 123):
        field = Relief(seed)
        print(seed, end=": ")
        check(field)
        divides(field)
        if seed == 42:
            render(field)
