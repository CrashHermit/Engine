"""Run: uv run --with pillow python experiments/ocean-first/water.py"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq

from insertion import profile
from recursive import GAIN, INNER, PASS, SPILL, TOP


# Longitude, spill height (m), imposed inland water level (m) or no supply.
BASINS = ((-0.66, -45, None), (0.0, 35, -65), (0.66, 120, None))
WIDTH = 0.30
SCALE = 0.24
METERS = 1000
EPS = 1e-8
LAND, OCEAN, LAKE = range(3)


def bend(z):
    return (
        0.045 * np.sin(15 * z) + 0.018 * np.sin(39 * z + 0.3) + 0.006 * np.sin(88 * z)
    )


def shift(lon):
    return (
        0.047 * np.sin(9 * lon + 0.3)
        + 0.018 * np.sin(21 * lon)
        + 0.009 * np.cos(53 * lon)
        + 0.004 * np.sin(116 * lon)
    )


def source(x, y, z):
    # Two invertible shears. The vertical derivative stays positive since
    # |shift| <= 0.078 and |d(1-z^2)^2/dz| <= 4. Both poles stay fixed.
    angle = np.arctan2(y, x) + bend(z)
    lon = (angle + np.pi) % (2 * np.pi) - np.pi
    return lon, z + (1 - z * z) ** 2 * shift(lon)


def xyz(lon, z):
    r = np.sqrt(1 - z * z)
    return r * np.cos(lon), r * np.sin(lon), z


def world(lon, height):
    # Invert the coordinate change only to place independent test probes.
    z = brentq(lambda z: z + (1 - z * z) ** 2 * shift(lon) - height, -1, 1, xtol=1e-15)
    return xyz(lon - bend(z), z)


@dataclass
class Surface:
    height: np.ndarray
    basin: np.ndarray

    def water(self, sea):
        # Inside a closed saddle ring, sea level is not the local water level.
        marine = np.ones_like(self.height, dtype=bool)
        lake = np.zeros_like(marine)
        shore = np.zeros_like(marine)
        for i, (_, spill, level) in enumerate(BASINS):
            if sea > spill:
                continue
            inside = self.basin == i
            marine &= ~inside
            if level is not None:
                lake |= inside & (self.height < level - EPS)
                shore |= inside & (abs(self.height - level) <= EPS)
        ocean = marine & (self.height < sea - EPS)
        coast = marine & (abs(self.height - sea) <= EPS)
        return np.where(ocean, OCEAN, np.where(lake, LAKE, LAND)), coast, shore


def terrain(x, y, z):
    lon, vertical = source(x, y, z)
    height = METERS * vertical
    basin = np.full_like(height, -1, dtype=int)
    for i, (center, spill, _) in enumerate(BASINS):
        origin = spill / METERS + SCALE * SPILL
        r = np.hypot((lon - center) / WIDTH, (vertical - origin) / SCALE)
        height = height - METERS * SCALE * GAIN * profile(np.minimum(r, 1))
        # The lowest point of this enclosing ring is the southward saddle.
        basin = np.where(r < PASS - 1e-12, i, basin)
    return Surface(height, basin)


def check():
    for i, (center, spill, level) in enumerate(BASINS):
        origin = spill / METERS + SCALE * SPILL
        floor = terrain(*world(center, origin - SCALE * INNER))
        assert (
            floor.basin == i
            and abs(floor.height - (origin - SCALE * TOP) * METERS) < EPS
        )
        assert floor.height < 0
        expected = LAKE if level is not None else LAND
        for sea, kind in (
            (spill - 1e-5, expected),
            (spill, expected),
            (spill + 1e-5, OCEAN),
        ):
            assert floor.water(sea)[0] == kind
        a = np.linspace(0, 2 * np.pi, 129)
        ring = [
            world(center + WIDTH * PASS * np.sin(t), origin - SCALE * PASS * np.cos(t))
            for t in a
        ]
        heights = terrain(*np.array(ring).T).height
        assert abs(heights.min() - spill) < EPS
        path = np.r_[
            np.linspace(INNER, PASS, 81), np.linspace(PASS, 1, 81), (origin + 1) / SCALE
        ]
        route = np.array(
            [world(center, origin - SCALE * t) for t in path[:-1]] + [(0, 0, -1)]
        )
        assert abs(terrain(*route.T).height.max() - spill) < EPS

        # On the north side the closed basin crosses the sea datum, but that
        # contour is not a coast. After flooding it is a marine shoreline.
        def contour(target):
            r = brentq(
                lambda r: METERS * (origin + SCALE * (r - GAIN * profile(r))) - target,
                0,
                PASS,
                xtol=1e-15,
            )
            return terrain(*world(center, origin + SCALE * r))

        assert not contour(spill - 1).water(spill - 1)[1]
        assert contour(spill + 1).water(spill + 1)[1]
        if level is not None:
            lake_edge = contour(level)
            assert lake_edge.water(0)[2] and not lake_edge.water(0)[1]
            assert not lake_edge.water(70)[2] and lake_edge.water(70)[0] == OCEAN
        print(
            f"basin {i + 1}: floor {floor.height:.2f} m, spill {spill} m, below/at/above passed"
        )
    assert terrain(0, 0, -1).water(0)[0] == OCEAN
    assert terrain(0, 0, 1).water(0)[0] == LAND


def render():
    # Equal-area crop. Pixel adjacency is used only for drawing thin outlines.
    w, h = 1200, 446
    lon = np.linspace(-1.04, 1.04, w)[None, :]
    z = np.linspace(0.575, -0.197, h)[:, None]
    surface = terrain(*xyz(lon, z))
    height = surface.height
    dy, dx = np.gradient(height)
    light = np.clip(
        (1 + 0.085 * dx + 0.048 * dy) / np.sqrt(1 + 0.012 * (dx * dx + dy * dy)),
        0.4,
        1.35,
    )
    background = (19, 35, 45)
    image = Image.new("RGB", (w, 2 * h + 178), background)
    labels = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=17)
    for row, sea in enumerate((0, 70)):
        kind, _, _ = surface.water(sea)
        top = row * (h + 62)
        labels.text((18, top + 19), f"Sea level {sea:+} m", font=font, fill="white")
        labels.text(
            (w - 18, top + 20),
            "Passes:    -45 m                             +35 m                             +120 m",
            anchor="ra",
            font=small,
            fill="#cedde1",
        )
        ramp = [
            [184, 161, 114],
            [193, 184, 128],
            [111, 155, 106],
            [75, 118, 84],
            [173, 163, 133],
        ]
        color = np.stack(
            [
                np.interp(height, [-350, 0, 80, 300, 600], channel)
                for channel in np.array(ramp).T
            ],
            axis=-1,
        )
        color[(kind == LAND) & (height < sea)] = [202, 151, 83]
        color *= 0.50 + 0.52 * light[..., None]
        for body, deep, shallow, edge, level in (
            (OCEAN, [18, 57, 92], [61, 148, 168], [255, 232, 174], sea),
            (LAKE, [20, 132, 127], [87, 195, 164], [193, 255, 211], BASINS[1][2]),
        ):
            mask = kind == body
            depth = np.exp(-np.maximum(0, level - height[mask]) / 85)[:, None]
            color[mask] = deep + depth * (np.array(shallow) - deep)
            boundary = np.zeros_like(mask)
            boundary[1:] |= mask[1:] != mask[:-1]
            boundary[:, 1:] |= mask[:, 1:] != mask[:, :-1]
            color[boundary] = edge
        image.paste(Image.fromarray(color.clip(0, 255).astype("uint8")), (0, top + 62))
    for x, name, color in (
        (20, "Ocean", "#4598b2"),
        (225, "Inland lake", "#53bda8"),
        (490, "Dry below sea level", "#ca9753"),
        (860, "Land above sea level", "#81a672"),
    ):
        labels.rectangle((x, 2 * h + 142, x + 20, 2 * h + 162), fill=color)
        labels.text((x + 31, 2 * h + 142), name, font=small, fill="white")
    image.save(Path(__file__).with_name("water.png"))


if __name__ == "__main__":
    check()
    render()
