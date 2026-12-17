"""Run: uv run --with pillow python experiments/ocean-first/river-region.py"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from region import LENGTH, NORTH, SOUTH, SHORE, Region, check, colors


START = 5.0
END = 59.0  # Mountain relief ends before the two enclosed depressions.


@dataclass
class Reach:
    join: float
    share: float
    parent: int
    source: float


class Catchment:
    def __init__(self, region, i, rng):
        self.region = region
        self.center = region.passes[i]
        divides = np.r_[region.crest.x[0], region.peaks, region.crest.x[-1]]
        self.edges = divides[i : i + 2]
        self.phases = rng.uniform(0, 2 * np.pi, 7)
        self.width = np.min(abs(self.edges - self.center))
        self.sides = [self.branches(rng) for _ in self.edges]

    @staticmethod
    def branches(rng):
        # Work inland from a trunk. Later (more seaward) joins enclose earlier
        # branches. A smaller tributary can occupy the gap between two arms.
        count = rng.integers(2, 5)
        joins = np.linspace(15, rng.uniform(32, 52), count) + rng.uniform(-2, 2, count)
        starts = np.linspace(0.26, 0.90, count) + rng.uniform(-0.08, 0.08, count)
        arms = []
        for j, (join, share) in enumerate(zip(joins, starts, strict=True)):
            if j:
                parent = arms[-1]
                junction = rng.uniform(parent.source + 3, parent.join - 1)
                arms.append(
                    Reach(
                        junction,
                        rng.uniform(0.35, 0.8),
                        len(arms) - 1,
                        rng.uniform(START, junction - 2),
                    )
                )
            arms.append(Reach(join, share, -1, rng.uniform(START, 0.55 * join)))
        return arms

    def trunk(self, d):
        p = self.phases
        wave = (
            0.19 * np.sin(d / 6 + p[0])
            + 0.055 * np.sin(d / 2.35 + p[1])
            + 0.017 * np.sin(d / 0.84 + p[2])
        )
        return (
            self.center
            + self.width * wave * np.sin(np.pi * np.clip(d / END, 0, 1)) ** 2
        )

    def tracks(self, side, d):
        # Fractions from the moving trunk to a fixed divide. An arm collapses
        # onto its parent at the join and never crosses the next channel.
        arms = self.sides[side]
        q = [arm.share * np.maximum(0, 1 - (d / arm.join) ** 2) for arm in arms]
        for i, arm in enumerate(arms):
            if arm.parent >= 0:
                q[i] = q[arm.parent] + q[i] * (q[i + 1] - q[arm.parent])
        return q

    def stretch(self, side, d):
        # A positive scale in odds coordinates bends one side independently
        # while keeping both the trunk and the divide fixed.
        a, b = self.phases[3 + 2 * side : 5 + 2 * side]
        return np.exp(0.64 * np.sin(d / 4.1 + a) + 0.19 * np.sin(d / 1.7 + b))

    def position(self, side, q, d):
        fraction = q / (q + (1 - q) * self.stretch(side, d))
        trunk = self.trunk(d)
        return trunk + fraction * (self.edges[side] - trunk)

    def section(self, side, u, d):
        edge = self.edges[side]
        trunk = self.trunk(d)
        fraction = np.clip((u - trunk) / (edge - trunk), 0, 1)
        scaled = fraction * self.stretch(side, d)
        q = scaled / (1 - fraction + scaled)
        floor = self.region.ground(self.center, d)[0]
        divide = self.region.ground(edge, d)[0]
        # Choose a bed between two descending profiles. Lateral separation
        # decreases downstream, so each bed descends to the shared junction.
        left = np.zeros_like(d)
        elevation = np.zeros_like(d)
        for right in self.tracks(side, d):
            span = right - left
            inside = (left <= q) & (q < right)
            t = (q[inside] - left[inside]) / span[inside]
            ridge = 0.72 * span[inside] * np.sin(np.pi * t)
            elevation[inside] = 0.55 * q[inside] + ridge
            left = right
        outside = q >= left
        t = (q[outside] - left[outside]) / (1 - left[outside])
        elevation[outside] = 0.55 * left[outside] + (1 - 0.55 * left[outside]) * t
        return floor + elevation * (divide - floor)

    def paths(self):
        d = np.linspace(START, SHORE, 801)
        yield self.trunk(d), d, 0
        for side, arms in enumerate(self.sides):
            for i, arm in enumerate(arms):
                d = np.linspace(arm.source, arm.join, 201)
                q = self.tracks(side, d)[i]
                yield (
                    self.position(side, q, d),
                    d,
                    1 if arm.parent < 0 else 2,
                )


class Landscape:
    def __init__(self, seed):
        self.region = Region(seed)
        rng = np.random.default_rng([seed, 731])
        self.fans = [
            Catchment(self.region, i, rng) for i in range(len(self.region.passes))
        ]

    def ground(self, u, d):
        u, d = np.broadcast_arrays(u, d)
        h, lake = self.region.ground(u, d)
        h = np.asarray(h)
        active = (d > 0) & (d < END)
        for fan in self.fans:
            mask = active & (fan.edges[0] <= u) & (u < fan.edges[1])
            if not mask.any():
                continue
            x, y = u[mask], d[mask]
            right = x >= fan.trunk(y)
            shaped = np.empty_like(y, dtype=float)
            for side, sel in enumerate((~right, right)):
                shaped[sel] = fan.section(side, x[sel], y[sel])
            t = np.minimum(y / START, 1)
            h[mask] += t * t * (3 - 2 * t) * (shaped - h[mask])
        return h, lake

    def sample(self, x, y):
        return self.ground(*self.region.coordinates(x, y))


def verify(land):
    region = land.region
    check(region)
    paths = [path for fan in land.fans for path in fan.paths()]
    u = np.concatenate([path[0] for path in paths])
    d = np.concatenate([path[1] for path in paths])
    h = land.sample(*region.world(u, d))[0]
    for i in (0, 400, 800, 1001):
        assert np.isclose(
            land.sample(*region.world(u[i], d[i]))[0], h[i], atol=1e-9, rtol=0
        )
    start = 0
    for x, y, order in paths:
        bed = h[start : start + len(x)]
        assert np.all(np.diff(bed) < 0), (x[0], y[-1], np.diff(bed).max())
        if order == 0:
            assert abs(bed[-1]) < 1e-8
        start += len(x)
    # Verify both adjacent banks and the shared endpoint on the finished field.
    for fan in land.fans:
        for side, arms in enumerate(fan.sides):
            joins = np.array([arm.join for arm in arms])
            tracks = fan.tracks(side, joins)
            q = np.diag(tracks)
            for i, arm in enumerate(arms):
                parent = tracks[arm.parent][i] if arm.parent >= 0 else 0
                assert q[i] == parent
            floor = region.ground(fan.center, joins)[0]
            divide = region.ground(fan.edges[side], joins)[0]
            junctions = fan.position(side, q, joins)
            actual = land.sample(*region.world(junctions, joins))[0]
            assert np.allclose(
                actual, floor + 0.55 * q * (divide - floor), atol=1e-8, rtol=0
            )
    gaps = 0
    for fan in land.fans:
        for side in range(2):
            d = np.linspace(START, 54, 99)
            tracks = np.array([np.zeros_like(d), *fan.tracks(side, d)])
            assert np.all(np.diff(tracks, axis=0) >= 0)
            locations = fan.position(side, tracks, d)
            left, right = locations[:-1], locations[1:]
            valid = abs(left - right) > 0.01
            bank = land.ground((left + right) / 2, d)[0]
            beds = land.ground(locations, d)[0]
            assert np.all(bank[valid] > np.maximum(beds[:-1], beds[1:])[valid])
            gaps += valid.sum()
    for points in (region.peaks, region.passes):
        assert np.array_equal(land.ground(points, 0.0)[0], region.crest(points))
    for center in region.basins:
        d = np.linspace(61, SHORE, 201)
        assert np.array_equal(land.ground(center, d)[0], region.ground(center, d)[0])
    return np.bincount([order for _, _, order in paths]), gaps


def render(land):
    region = land.region
    pixel = 0.125
    x = np.arange(0, LENGTH, pixel)[None, :]
    y = np.arange(NORTH, SOUTH, pixel)[:, None]
    u, d = region.coordinates(x, y)
    h, lake = land.ground(u, d)
    plan = Image.fromarray(colors(h, lake, pixel))
    box = (570, 220, 1530, 956)
    before = Image.fromarray(colors(*region.ground(u, d), pixel)).crop(box)
    after = plan.crop(box)
    draw = ImageDraw.Draw(plan)
    for fan in land.fans:
        for a, b, order in fan.paths():
            xx, yy = region.world(a, b)
            draw.line(
                list(zip(xx / pixel, (yy - NORTH) / pixel, strict=True)),
                fill=[(48, 114, 160), (64, 137, 169), (101, 165, 187)][order],
                width=[4, 2, 1][order],
            )
    draw.line((65, 1212, 465, 1212), fill="white", width=5)
    draw.text(
        (65, 1168),
        "50 km",
        font=ImageFont.load_default(size=30),
        fill="white",
        stroke_width=2,
        stroke_fill="#213533",
    )
    plan.resize((1248, 768), Image.Resampling.LANCZOS).save(
        Path(__file__).with_name("river-region.png")
    )
    comparison = Image.new("RGB", (1208, 510), "#14232a")
    labels = ImageDraw.Draw(comparison)
    for i, (tile, title) in enumerate(
        ((before, "Original relief"), (after, "Branching valleys and divides"))
    ):
        comparison.paste(
            tile.resize((600, 460), Image.Resampling.LANCZOS), (608 * i, 50)
        )
        labels.text(
            (608 * i + 14, 13),
            title,
            fill="white",
            font=ImageFont.load_default(size=20),
        )
    comparison.save(Path(__file__).with_name("river-comparison.png"))


if __name__ == "__main__":
    for seed in (7, 42, 123):
        land = Landscape(seed)
        print(seed, verify(land), flush=True)
        if seed == 42:
            render(land)
