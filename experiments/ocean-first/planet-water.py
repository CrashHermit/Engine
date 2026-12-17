"""Run: uv run --with pillow python experiments/ocean-first/planet-water.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq


# One minimum per longitude sector. Pass i links i to i+1 around the globe.
FLOOR = np.array([-3450, -2600, -1150, -580, -310, -430, -950, -2200])
PASS = np.array([-1550, -420, 185, -135, 45, 460, -180, -770])
N = len(FLOOR)
POLE = 3100
ARC = 2 * np.pi / N
RADIUS = 6371  # km
AREA = 4 * np.pi * RADIUS**2


def bed(i, t):
    # Monotone on either side of the floor. t in [-1,1] spans one sector.
    saddle = np.where(t < 0, PASS[i - 1], PASS[i])
    return FLOOR[i] + (saddle - FLOOR[i]) * np.sin(np.pi * t / 2) ** 2


def surface(lon, z, seed):
    # Alternating twists about orthogonal axes preserve spherical area. Thus
    # storage can be integrated in the much simpler unwarped coordinates.
    r = np.sqrt(1 - z * z)
    x, y = r * np.cos(lon), r * np.sin(lon)
    phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, 6)
    for phase, k, a in zip(
        phases,
        (3, 5, 9, 15, 29, 57),
        (0.38, 0.25, 0.10, 0.045, 0.018, 0.007),
        strict=True,
    ):
        angle = a * np.sin(k * x + phase)
        c, s = np.cos(angle), np.sin(angle)
        y, z = y * c - z * s, y * s + z * c
        x, y, z = z, y, -x
    sector = (np.arctan2(y, x) + np.pi) / ARC
    i = np.floor(sector).astype(int) % N
    base = bed(i, 2 * (sector % 1) - 1)
    return i, base + (POLE - base) * z**2


class Storage:
    def __init__(self, order):
        # Integrate water depth analytically over z, then by Gauss quadrature
        # over the wet part of each half-sector. Units: global equivalent meters.
        t, w = np.polynomial.legendre.leggauss(order)
        self.t = (1 + t) / 2
        self.w = w / 2

    def volume(self, ids, level):
        i = np.array(ids)[:, None, None]
        sign = np.array([-1, 1])[None, :, None]
        ridge = np.where(sign < 0, PASS[i - 1], PASS[i])
        wet = (
            2
            / np.pi
            * np.arcsin(np.sqrt(np.clip((level - FLOOR[i]) / (ridge - FLOOR[i]), 0, 1)))
        )
        h = bed(i, sign * wet * self.t)
        depth = np.maximum(0, level - h)
        return np.sum(self.w * wet * depth * np.sqrt(depth / (POLE - h))) / (3 * N)


class Basin:
    def __init__(self, ids, children=(), entry=()):
        self.ids = ids
        self.children = children
        self.entry = entry
        self.amount = 0.0

    def cap(self, storage, sill):
        self.sill = sill
        self.capacity_total = storage.volume(self.ids, sill)
        self.capacity = self.capacity_total - sum(
            c.capacity_total for c in self.children
        )

    def pour(self, source, amount):
        # Fill the source side to its pass, then spill down the opposite side.
        # A parent holds only the volume above its children's shared sill.
        if self.children:
            side = int(source in self.children[1].ids)
            amount = self.children[side].pour(source, amount)
            if amount > 0:
                amount = self.children[1 - side].pour(self.entry[1 - side], amount)
        used = min(amount, self.capacity - self.amount)
        self.amount += used
        return amount - used

    def levels(self, storage, result):
        if self.amount > 0:
            total = self.amount + sum(c.capacity_total for c in self.children)
            low = self.children[0].sill if self.children else FLOOR[self.ids[0]]
            result[self.ids] = brentq(
                lambda h: storage.volume(self.ids, h) - total,
                low,
                self.sill,
                xtol=1e-10,
            )
        else:
            for child in self.children:
                child.levels(storage, result)


def hierarchy(storage):
    # Join adjacent sublevel components in ascending saddle order. The final
    # cyclic edge opens a second route rather than joining two components.
    groups = [Basin([i]) for i in range(N)]
    for edge in np.argsort(PASS):
        j = (edge + 1) % N
        left, right = groups[edge], groups[j]
        if left is right:
            continue
        left.cap(storage, PASS[edge])
        right.cap(storage, PASS[edge])
        merged = Basin(left.ids + right.ids, (left, right), (edge, j))
        for i in merged.ids:
            groups[i] = merged
    groups[0].cap(storage, POLE)
    return groups[0]


def connected(levels):
    labels = np.arange(N)
    for i, sill in enumerate(PASS):
        j = (i + 1) % N
        if min(levels[i], levels[j]) > sill + 1e-8:
            assert abs(levels[i] - levels[j]) < 1e-7
            labels[labels == labels[j]] = labels[i]
    return labels


def fill(storage, marine, inland):
    tree = hierarchy(storage)
    for source, volume in ((3, inland), (0, marine)):
        overflow = tree.pour(source, volume)
        assert overflow == 0
    levels = np.full(N, -np.inf)
    tree.levels(storage, levels)
    return levels, connected(levels)


def render(cases):
    w, h = 1080, 400
    # Put the map seam in the open ocean, away from the inland spillways.
    lon = np.linspace(0, 2 * np.pi, w, endpoint=False)[None, :]
    z = np.linspace(0.999, -0.999, h)[:, None]
    ids, height = surface(lon, z, 42)
    dy, dx = np.gradient(height)
    light = np.clip(1 + 0.003 * dx + 0.0015 * dy, 0.60, 1.4)
    palette = np.array(
        [
            [194, 149, 95],
            [197, 183, 120],
            [118, 154, 103],
            [75, 117, 88],
            [152, 143, 115],
            [236, 236, 228],
        ]
    )
    land = (
        np.stack(
            [
                np.interp(height, [-800, -50, 220, 750, 1900, 3100], c)
                for c in palette.T
            ],
            axis=-1,
        )
        * light[..., None]
    )
    img = Image.new("RGB", (w, len(cases) * (h + 54)), "#142531")
    draw = ImageDraw.Draw(img)
    for row, (title, volume, levels, labels) in enumerate(cases):
        color = land.copy()
        sea = levels[0]
        water = height < levels[ids]
        ocean = water & (labels[ids] == labels[0])
        for mask, deep, shallow in (
            (ocean, [18, 53, 92], [65, 154, 183]),
            (water & ~ocean, [21, 117, 117], [95, 201, 165]),
        ):
            mix = np.exp((height[mask] - levels[ids[mask]]) / 430)[:, None]
            color[mask] = deep + mix * (np.array(shallow) - deep)
        dry = ~water & (height < sea)
        color[dry] = [203, 142, 75] * light[dry, None]
        border = water != np.roll(water, 1, axis=1)
        border[1:] |= water[1:] != water[:-1]
        color[border] = [246, 229, 179]
        top = row * (h + 54)
        draw.text(
            (14, top + 14), title, font=ImageFont.load_default(size=20), fill="white"
        )
        draw.text(
            (w - 14, top + 16),
            f"{volume * AREA / 1e9:.1f} million cubic km   /   ocean {sea:+.0f} m",
            anchor="ra",
            font=ImageFont.load_default(size=17),
            fill="#cee1eb",
        )
        img.paste(Image.fromarray(color.clip(0, 255).astype("uint8")), (0, top + 54))
    img.save(Path(__file__).with_name("planet-water.png"))


if __name__ == "__main__":
    storage = Storage(64)
    reference = Storage(128)
    cases = []
    # The first inland spill fills E below its rim while D stays at the pass.
    # At exact contact two full basins remain separate under strict sublevels.
    for ids, level in (([3, 4], -135), ([3, 4, 5], 45)):
        volume = storage.volume(ids, level)
        for offset in (-0.001, 0, 0.001):
            heights, groups = fill(storage, 0, volume + offset)
            assert (groups[3] == groups[ids[-1]]) == (offset > 0)
    for offset in (-0.001, 0, 0.001):
        heights, groups = fill(
            storage, storage.volume(list(range(N)), 185) - 27 + offset, 27
        )
        assert (groups[0] == groups[3]) == (offset > 0)
    # Once all basins share the sea, the last land bridge is the highest
    # equatorial pass. Opening it adds a route, not a new marine component.
    for offset in (-0.001, 0.001):
        heights, groups = fill(
            storage, storage.volume(list(range(N)), max(PASS)) + offset, 0
        )
        assert len(set(groups)) == 1
        assert np.count_nonzero(PASS > heights[0]) == int(offset < 0)
    for title, marine, inland in [
        ("First spill into a neighboring basin", 290, 5.3),
        ("Three basins form an inland sea", 350, 27),
        ("The inland sea joins the ocean", 440, 27),
        ("The last land bridge submerges", 570, 27),
    ]:
        levels, labels = fill(storage, marine, inland)
        stored = sum(
            reference.volume([i], h) for i, h in enumerate(levels) if np.isfinite(h)
        )
        print(title, levels.round(2), labels, "balance", stored - marine - inland)
        assert abs(stored - marine - inland) < 1e-5
        cases.append((title, marine + inland, levels, labels))
    assert cases[0][2][3] == -135 and -310 < cases[0][2][4] < -135
    assert not np.isfinite(cases[0][2][5])
    assert cases[1][3][3] == cases[1][3][4] == cases[1][3][5] != cases[1][3][0]
    assert len(set(cases[2][3])) == 1 and 185 < cases[2][2][0] < 460
    render(cases)
