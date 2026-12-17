"""Run: uv run --with pillow --with shapely python experiments/ocean-first/network.py"""

from importlib import import_module
from pathlib import Path

import numpy as np
import shapely as shp
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from region import BASIN_SIZE, BASIN_Y, SHORE, Region


# Regional coordinates in km: u follows the crest, d increases toward the sea.
WEST, EAST = -19, 279
MIN_SOURCES = 8


def clear(region, a, b):
    """Keep the entire segment outside both closed-basin footprints."""
    free = np.ones(len(a), dtype=bool)
    scale = np.array([9.0, BASIN_SIZE])
    delta = (b - a) / scale
    den = np.sum(delta**2, axis=1)
    for center in region.basins:
        p = (a - [center, BASIN_Y]) / scale
        t = np.clip(-np.sum(p * delta, axis=1) / den, 0, 1)
        free &= np.sum((p + t[:, None] * delta) ** 2, axis=1) > 1
    return free


def grow(region, seed):
    rng = np.random.default_rng([seed, 413])
    mouths = np.column_stack((region.passes, np.full(len(region.passes), SHORE)))
    sites = rng.uniform([WEST, 1], [EAST, SHORE - 3], (8400, 2))
    for center in region.basins:
        sites = sites[
            np.hypot((sites[:, 0] - center) / 9, (sites[:, 1] - BASIN_Y) / BASIN_SIZE)
            > 1.02
        ]
    points = np.vstack((mouths, sites))
    # Empty diameter disks give a planar neighbor graph, without terrain cells.
    tree = cKDTree(points)
    i, j = tree.query_pairs(9, output_type="ndarray").T
    middle = (points[i] + points[j]) / 2
    length = np.linalg.norm(points[i] - points[j], axis=1)
    keep = tree.query(middle)[0] >= length / 2 - 1e-10
    i, j = i[keep], j[keep]
    keep = clear(region, points[i], points[j])
    i, j = i[keep], j[keep]
    # Broad variations in traversal cost favor different routes inland.
    a, b, c = rng.uniform(0, 2 * np.pi, 3)
    u, d = ((points[i] + points[j]) / 2).T
    resistance = np.exp(
        0.52 * np.sin(u / 14 + d / 19 + a)
        + 0.37 * np.sin(u / 7 - d / 9 + b)
        + 0.26 * np.cos(u / 4 + d / 5 + c)
    )
    cost = resistance * np.linalg.norm(points[i] - points[j], axis=1)
    graph = csr_matrix((cost, (i, j)), shape=(len(points), len(points)))
    roots = np.arange(len(mouths))
    distance, parent, owner = dijkstra(
        graph, directed=False, indices=roots, min_only=True, return_predecessors=True
    )
    assert np.isfinite(distance).all()
    ids = np.arange(len(mouths), len(points))
    assert np.all(distance[ids] > distance[parent[ids]])
    assert np.array_equal(owner[parent[ids]], owner[ids])
    # Upstream site count controls display width, not physical discharge.
    count = np.ones(len(points), dtype=int)
    count[roots] = 0
    for k in ids[np.argsort(distance[ids])[::-1]]:
        count[parent[k]] += count[k]
    assert count[roots].sum() == len(sites)
    active = ids[count[ids] >= MIN_SOURCES]
    assert np.all(count[roots] >= MIN_SOURCES)
    return points, parent, owner, count, active


def reaches(points, parent, active):
    incoming = np.bincount(parent[active], minlength=len(points))
    for source in active[incoming[active] != 1]:
        chain = [source, parent[source]]
        while incoming[chain[-1]] == 1 and parent[chain[-1]] >= 0:
            chain.append(parent[chain[-1]])
        yield np.array(chain)


def smooth(region, points, chains):
    # Round degree-two corners only. Limit the cut by clearance to every
    # nonincident edge, so the original tree's junctions stay untouched.
    edges = np.vstack([np.column_stack((ids[:-1], ids[1:])) for ids in chains])
    lines = shp.linestrings(points[edges])
    tree = shp.STRtree(lines)
    lengths = shp.length(lines)
    radius = np.full(len(points), np.inf)
    for column in edges.T:
        np.minimum.at(radius, column, 0.45 * lengths)
    nodes = np.unique(edges)
    pt = shp.points(points[nodes])
    k, j = tree.query(pt, predicate="dwithin", distance=radius[nodes] * 2.5)
    other = (edges[j, 0] != nodes[k]) & (edges[j, 1] != nodes[k])
    k, j = k[other], j[other]
    np.minimum.at(radius, nodes[k], 0.4 * shp.distance(pt[k], lines[j]))
    for center in region.basins:
        clearance = (
            np.hypot((points[:, 0] - center) / 9, (points[:, 1] - BASIN_Y) / BASIN_SIZE)
            - 1
        )
        radius = np.minimum(radius, clearance * BASIN_SIZE)
    t = np.linspace(0, 1, 6)[None, :, None]
    for ids in chains:
        p = points[ids]
        origin = p[1:-1, None, :]
        offsets = np.stack((p[:-2], p[2:]), axis=1) - origin
        offsets *= radius[ids[1:-1], None, None] / np.linalg.norm(
            offsets, axis=2, keepdims=True
        )
        curve = origin + (1 - t) ** 2 * offsets[:, :1] + t**2 * offsets[:, 1:]
        yield np.vstack((p[0], curve.reshape(-1, 2), p[-1]))


def verify(region, points, parent, owner, count, active, chains, curves):
    assert sum(len(ids) - 1 for ids in chains) == len(active)
    assert len(set(owner[active])) == len(region.passes)
    for ids, line in zip(chains, curves, strict=True):
        assert np.array_equal(line[[0, -1]], points[ids[[0, -1]]])
        assert np.all(parent[ids[:-1]] == ids[1:])
        assert np.all(count[ids[1:]] >= count[ids[:-1]])
    assert shp.is_simple(
        shp.multilinestrings([shp.LineString(line) for line in curves])
    )
    a = np.vstack([line[:-1] for line in curves])
    b = np.vstack([line[1:] for line in curves])
    assert (
        clear(region, a, b).all() and a[:, 1].max() < SHORE and b[:, 1].max() <= SHORE
    )
    old = np.searchsorted(region.peaks, points[active, 0])
    shifted = np.mean(old != owner[active])
    print(
        f"{len(chains)} reaches, {len(active)} active edges, {shifted:.1%} outside old outlet strips, upstream sites per outlet: {count[: len(region.passes)]}"
    )


def render(region, chains, curves, count, owner):
    scale = 8
    width, height = 320 * scale, 136 * scale
    x = np.arange(width)[None, :] / scale - 30
    y = np.arange(height)[:, None] / scale - 23
    d = y - region.axis(x)
    # This is context only. Do not drape new streams over obsolete valleys.
    tint = np.clip(d / SHORE, 0, 1)[..., None]
    rgb = (1 - tint) * np.array([210, 201, 171]) + tint * np.array([239, 235, 207])
    rgb[d < 0] = [177, 172, 151]
    rgb[d >= SHORE] = [39, 84, 106]
    rgb[(d >= SHORE) & (d < SHORE + 1)] = [91, 150, 158]
    backdrop = Image.fromarray(rgb.astype("uint8"))
    targets = ImageDraw.Draw(backdrop)

    def project(u, d):
        x, y = region.world(u, d)
        return np.column_stack(((x + 30) * scale, (y + 23) * scale))

    angle = np.linspace(0, 2 * np.pi, 160)
    for center in region.basins:
        boundary = project(
            center + 9 * np.cos(angle), BASIN_Y + BASIN_SIZE * np.sin(angle)
        )
        targets.polygon(
            boundary.ravel().tolist(), fill="#b3c9be", outline="#699c99", width=2
        )
    palette = [
        "#0c5878",
        "#137c77",
        "#42538b",
        "#087c93",
        "#244e77",
        "#16786e",
        "#364887",
        "#057693",
        "#235e70",
    ]
    result = Image.new("RGB", (width, height * 2 + 240), "#122833")
    text = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=40)
    small = ImageFont.load_default(size=30)
    old = import_module("river-region").Landscape(42)
    for row, title in enumerate(("Fixed catchment strips", "Competing river trees")):
        layer = backdrop.copy()
        draw = ImageDraw.Draw(layer)
        if not row:
            for i, fan in enumerate(old.fans):
                for u, d, order in fan.paths():
                    draw.line(
                        project(u, d).ravel().tolist(),
                        fill=palette[i],
                        width=[7, 4, 3][order],
                    )
        else:
            for ids, line in zip(chains, curves, strict=True):
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                samples = np.union1d(arc, np.arange(0, arc[-1], 0.2))
                path = project(*(np.interp(samples, arc, c) for c in line.T))
                draw.line(
                    path.ravel().tolist(),
                    fill=palette[owner[ids[0]]],
                    width=round(1.25 * count[ids[0]] ** 0.30),
                    joint="curve",
                )
        for i, p in enumerate(region.passes):
            px, py = project(p, SHORE)[0]
            draw.ellipse(
                (px - 10, py - 10, px + 10, py + 10),
                fill="#ffd17b",
                outline="#122833",
                width=3,
            )
        top = row * (height + 120)
        text.text((38, top + 33), title, font=font, fill="white")
        text.text(
            (width - 36, top + 40),
            "Seed 42   /   9 coastal outlets   /   2 enclosed basins",
            anchor="ra",
            font=small,
            fill="#c5d5d8",
        )
        result.paste(layer, (0, top + 120))
    result.resize((width // 2, height + 120), Image.Resampling.LANCZOS).save(
        Path(__file__).with_name("network.png")
    )


if __name__ == "__main__":
    for seed in (7, 42, 123):
        region = Region(seed)
        points, parent, owner, count, active = grow(region, seed)
        chains = list(reaches(points, parent, active))
        curves = list(smooth(region, points, chains))
        print(seed, end=": ")
        verify(region, points, parent, owner, count, active, chains, curves)
        if seed == 42:
            render(region, chains, curves, count, owner)
