"""Regional height in meters; horizontal coordinates in km. Run with uv run --with pillow python experiments/ocean-first/region.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from insertion import profile
from recursive import GAIN, INNER, PASS, SPILL, TOP


LENGTH = 260
NORTH = -45
SOUTH = 115
SHORE = 84
GRADE = 7.0
PLAIN = GRADE * (SHORE - 1)  # The rounded first 2 km lose one km of grade.
BASIN_Y = 67
BASIN_SIZE = 6


def wave(x, phase):
    return np.sin(2 * np.pi * x + phase)


class Region:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.phase = rng.uniform(0, 2 * np.pi, 12)
        # Alternating peaks and low passes; continue beyond the map edges.
        knots = np.linspace(-18, 278, 19) + rng.uniform(-3.5, 3.5, 19)
        levels = rng.uniform(1250, 2050, len(knots))
        levels[::2] = rng.uniform(2800, 4250, len(knots[::2]))
        # A shoulder one fifth of the way from each summit to its passes
        # sharpens the summit without adding another extremum.
        peaks = np.repeat(np.arange(0, len(knots), 2), 2)[1:-1]
        passes = np.repeat(np.arange(1, len(knots), 2), 2)
        shoulders = 0.8 * knots[peaks] + 0.2 * knots[passes]
        heights = 0.7 * levels[peaks] + 0.3 * levels[passes]
        positions = np.r_[knots, shoulders]
        order = positions.argsort()
        self.crest = PchipInterpolator(positions[order], np.r_[levels, heights][order])
        self.peaks = knots[2:-1:2]
        self.passes = knots[1::2]
        self.basins = self.peaks[[1, 5]]
        self.spurs = PchipInterpolator(knots, np.arange(len(knots)))

    def axis(self, x):
        p = self.phase
        return (
            8 * wave(x / 146, p[0])
            + 4 * wave(x / 68, p[1])
            + 1.7 * wave(x / 29, p[2])
            + 0.65 * wave(x / 13, p[3])
        )

    def shift(self, u, d):
        # A lateral shear followed by a vertical one. The first is monotone
        # in u because the magnitude of its u derivative is bounded below 1.
        p = self.phase
        return (
            6 * wave(d / 119, p[4])
            + 2.1 * wave(d / 43, p[5])
            + 0.65 * wave(d / 17, p[6])
            + 0.18 * wave(d / 6, p[7])
            + 7 * wave(u / 109 + d / 135, p[8])
            + 1.6 * wave(u / 44 - d / 48, p[9])
        )

    def world(self, u, d):
        x = u + self.shift(u, d)
        return x, d + self.axis(x)

    def coordinates(self, x, y):
        d = y - self.axis(x)
        u = x
        for _ in range(6):
            slope = (
                1
                + (14 * np.pi / 109)
                * np.cos(2 * np.pi * (u / 109 + d / 135) + self.phase[8])
                + (3.2 * np.pi / 44)
                * np.cos(2 * np.pi * (u / 44 - d / 48) + self.phase[9])
            )
            u = u - (u + self.shift(u, d) - x) / slope
        return u, d

    def ground(self, u, d):
        # Compact positive terms decay away from the crest. Different reaches
        # produce alternating buttresses and incised valleys on the same slope.
        distance = np.abs(d)
        fall = np.where(distance < 2, distance**2 / 4, distance - 1)
        floor = PLAIN - GRADE * fall
        t = self.spurs(u)
        broad = np.cos(np.pi * t / 2) ** 2
        # Each crest interval has its own tapered spur lengths. Keep every
        # term positive and decreasing with distance, including between spurs.
        shoulder = np.sin(np.pi * t) ** 2
        phase = 1.65 * t + 0.33 * wave(u / 51, self.phase[10])
        secondary = wave(phase, self.phase[11]) ** 2
        fine = wave(3.7 * t + 0.14 * wave(phase, self.phase[6]), self.phase[2]) ** 2
        distance = distance / np.where(d < 0, 0.78, 1.0)
        reach = 10 + 43 * broad
        fingers = 9 + 22 * broad + 26 * shoulder * secondary
        relief = np.zeros_like(distance, dtype=float)
        for weight, span in (
            (0.16, 59),
            (0.30, reach),
            (0.28, fingers),
            (0.15, 4 + 12 * broad + 13 * shoulder * fine),
            (0.11, 1.5 + 4 * broad + 3 * shoulder * secondary),
        ):
            relief += weight * np.maximum(0, 1 - (distance / span) ** 2) ** 3
        h = floor + (self.crest(u) - PLAIN) * relief
        lake = np.zeros_like(h, dtype=bool)
        for center in self.basins:
            a = (u - center) / 9
            b = (d - BASIN_Y) / BASIN_SIZE
            r = np.hypot(a, b)
            h -= GRADE * BASIN_SIZE * GAIN * profile(np.minimum(r, 1))
            lake |= (r < PASS) & (h < self.spill() - 6)
        return h, lake

    def spill(self):
        return GRADE * (SHORE - BASIN_Y - BASIN_SIZE * SPILL)


def check(region):
    assert 14 * np.pi / 109 + 3.2 * np.pi / 44 < 1
    assert np.min(np.abs(region.basins[:, None] - region.passes)) > 9

    # Check actual world-coordinate queries, including inverse shears.
    def at(u, d):
        x, y = region.world(u, d)
        uu, dd = region.coordinates(x, y)
        assert np.max(np.abs(u - uu)) < 1e-9
        return region.ground(uu, dd)[0]

    for points, sign in ((region.peaks, 1), (region.passes, -1)):
        h = at(points, 0)
        assert np.allclose(h, region.crest(points))
        for step in (-0.25, 0.25):
            assert np.all(sign * (h - at(points + step, 0)) > 0)
            assert np.all(h > at(points, step))
    s = np.linspace(0, SHORE, 841)
    channels = at(region.passes[:, None], s)
    assert np.all(np.diff(channels, axis=1) < 0)
    assert np.allclose(channels[:, -1], 0) and np.all(at(region.passes, SHORE + 1) < 0)
    angle = np.linspace(0, 2 * np.pi, 257)
    for center in region.basins:
        ring = at(
            center + 9 * PASS * np.sin(angle),
            BASIN_Y + BASIN_SIZE * PASS * np.cos(angle),
        )
        downstream = at(center, np.linspace(BASIN_Y + BASIN_SIZE * PASS, SHORE, 201))
        bottom = at(center, BASIN_Y + BASIN_SIZE * INNER)
        assert abs(bottom - GRADE * (SHORE - BASIN_Y - BASIN_SIZE * TOP)) < 1e-8
        assert abs(ring.min() - region.spill()) < 1e-8
        assert np.all(np.diff(downstream) < 0) and np.isclose(downstream[0], ring.min())
    return channels[:, 0]


def colors(h, lake, pixel):
    heights = [-300, -60, -1, 0, 30, 170, 550, 1100, 1600, 2100, 2550, 3100, 3650, 4300]
    rgb = np.array(
        [
            [17, 48, 72],
            [30, 95, 120],
            [73, 150, 159],
            [222, 211, 163],
            [174, 189, 126],
            [116, 152, 97],
            [68, 118, 83],
            [57, 96, 76],
            [101, 122, 81],
            [160, 153, 110],
            [153, 134, 110],
            [162, 155, 145],
            [230, 233, 230],
            [253, 253, 253],
        ]
    )
    ground = np.stack([np.interp(h, heights, channel) for channel in rgb.T], axis=-1)
    dy, dx = np.gradient(h, pixel * 1000)
    light = (1 + 3.2 * dx + 2.2 * dy) / np.sqrt(1 + 10 * (dx * dx + dy * dy))
    occlusion = np.clip((gaussian_filter(h, 1.3 / pixel) - h) / 600, -0.3, 0.4)
    shade = np.clip(0.54 + 0.47 * light - occlusion, 0.36, 1.48)
    ground *= shade[..., None]
    ground[lake] = [49, 119, 147]
    return ground.clip(0, 255).astype("uint8")


def render(region):
    pixel = 0.125
    x = np.arange(0, LENGTH, pixel)[None, :]
    y = np.arange(NORTH, SOUTH, pixel)[:, None]
    u, d = region.coordinates(x, y)
    h, lake = region.ground(u, d)
    rgb = colors(h, lake, pixel)
    plan = Image.fromarray(rgb)
    draw = ImageDraw.Draw(plan)
    for center in region.passes:
        s = np.linspace(0, SHORE, 800)
        xx, yy = region.world(center, s)
        draw.line(
            list(zip(xx / pixel, (yy - NORTH) / pixel, strict=True)),
            fill=(51, 125, 161),
            width=3,
        )
    rgb = np.asarray(plan)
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
        Path(__file__).with_name("region.png")
    )
    # Draw frontmost relief for each screen column, looking inland from the sea.
    rows = np.rint(158 + (y - NORTH) * 4.5 - np.maximum(h, 0) * 0.048).astype(int)
    width = h.shape[1]
    cols = np.arange(width)
    front = np.full((886, width), -1, dtype=np.int32)
    assert rows.min() >= 0 and rows.max() < len(front)
    np.maximum.at(front, (rows, cols), np.arange(len(rows))[:, None])
    np.maximum.accumulate(front, axis=0, out=front)
    view = rgb[front, cols]
    view[front < 0] = [210, 225, 230]
    Image.fromarray(view).resize((1248, 532), Image.Resampling.LANCZOS).save(
        Path(__file__).with_name("region-relief.png")
    )


if __name__ == "__main__":
    for seed in (7, 42, 123):
        region = Region(seed)
        passes = check(region)
        peaks = region.crest(region.peaks)
        print(
            seed,
            "peaks",
            peaks.min(),
            peaks.max(),
            "passes",
            passes.min(),
            passes.max(),
            "spill",
            region.spill(),
        )
        if seed == 42:
            render(region)
