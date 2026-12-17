"""Run: uv run --with pillow python experiments/ocean-first/recursive.py"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq
from scipy.special import betainccinv

from insertion import profile


# Increasing the compact profile's amplitude leaves room on both flanks.
GAIN = 4
SCALE = 0.34
WIDTH = 0.75
SEA = 0.35
DEPTH = 5


def derivative(r):
    return 1 - 8 * GAIN * r * (1 - r) ** 2


INNER = brentq(derivative, 0, 1 / 3)
PASS = brentq(derivative, 1 / 3, 1)
TOP = INNER + GAIN * profile(INNER)
SPILL = PASS + GAIN * profile(PASS)


@dataclass
class Patch:
    parent: Patch | None
    side: int
    sign: int
    center: float
    scale: float
    offset: float = 0
    width: float = WIDTH
    children: list[Patch] = field(default_factory=list)

    def height(self, u, v):
        # Coordinates are oriented uphill for peaks, downhill for basins.
        f = v + GAIN * profile(np.minimum(np.hypot(u, v), 1))
        h = self.center + self.sign * self.scale * f
        for child in self.children:
            a = (v - child.offset) / child.width
            b = (h - child.center) * child.sign / child.scale
            inside = (u * child.side > 0) & (a * a + b * b < 1) & (abs(u) < 0.65)
            if inside.any():
                h[inside] = child.height(a[inside], b[inside])
        return h

    def parent_xy(self, u, v):
        parent = self.parent
        y = self.offset + self.width * u
        h = self.center + self.sign * self.scale * v
        f = (h - parent.center) * parent.sign / parent.scale
        # profile(r) = 2/3 times the complementary regularized beta(2,3).
        r = betainccinv(2, 3, (f - y) * 1.5 / GAIN)
        return self.side * np.sqrt(r * r - y * y), y

    def world(self, u, v, twist):
        node = self
        while node.parent is not None:
            u, v = node.parent_xy(u, v)
            node = node.parent
        z = SCALE * v
        lon = WIDTH * u - twist * z
        radius = np.sqrt(1 - z * z)
        return np.column_stack((radius * np.cos(lon), radius * np.sin(lon), z))


def grow(seed):
    rng = np.random.default_rng(seed)
    root = Patch(None, 0, 1, 0, SCALE)
    levels = [[root]]
    for generation in range(1, DEPTH):
        level = []
        for parent in levels[-1]:
            for side in (-1, 1):
                # A peak and an enclosed valley on opposite continental flanks;
                # subsequent branches add secondary peaks or interior basins.
                sign = side if generation == 1 else parent.sign
                offset = rng.uniform(-0.025, 0.025)
                width = rng.uniform(0.10, 0.14)
                extent = abs(offset) + width
                depth = rng.uniform(0.14, 0.19)
                # Reserve the entire child relief between the parent pass and
                # extremum. Bound the two chart edges for every allowed y.
                outer = extent + GAIN * profile(0.65)
                inner = -extent + GAIN * profile(np.hypot(0.06, extent))
                low = max(outer + depth, SEA / SCALE + depth * TOP)
                high = min(inner - depth, TOP - depth * TOP)
                assert low < high and np.hypot(0.65, extent) < PASS
                center = parent.center + parent.sign * parent.scale * rng.uniform(
                    low, high
                )
                child = Patch(
                    parent, side, sign, center, parent.scale * depth, offset, width
                )
                parent.children.append(child)
                level.append(child)
        levels.append(level)
    return levels


def sample(root, xyz, twist):
    x, y, z = xyz.T
    angle = np.arctan2(y, x) + twist * z
    lon = (angle + pi) % (2 * pi) - pi
    return root.height(lon / WIDTH, z / SCALE)


def verify(root, node, twist):
    def local(u, v):
        return sample(root, node.world(u, v, twist), twist)

    # Central differences in each invertible chart test the composed world,
    # not the isolated primitive. Hessian inertia is invariant at stationary points.
    step = 1e-4
    stencil = (
        np.array(
            [
                (0, 0),
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ]
        )
        * step
    )
    errors = []
    for r, expected in ((INNER, TOP), (PASS, SPILL)):
        u, v = stencil.T
        h = local(u, v + r)
        errors.append(abs(h[0] - (node.center + node.sign * node.scale * expected)))
        f = (h - node.center) * node.sign / node.scale
        gradient = (f[[1, 3]] - f[[2, 4]]) / (2 * step)
        assert np.linalg.norm(gradient) < 1e-5, gradient
        xx, yy = (f[[1, 3]] + f[[2, 4]] - 2 * f[0]) / step**2
        xy = (f[5] - f[6] - f[7] + f[8]) / (4 * step**2)
        assert xx < 0 and (xx * yy - xy**2 > 0) == (r == INNER)

    # Every escape crosses this ring. The central path attains its best pass.
    angle = np.linspace(0, 2 * pi, 129)
    ring = node.sign * local(PASS * np.sin(angle), PASS * np.cos(angle))
    threshold = node.sign * node.center + node.scale * SPILL
    t = np.linspace(0, 1, 129)
    path = [
        local(t * 0, INNER + (PASS - INNER) * t),
        local(t * 0, PASS + (1 - PASS) * t),
    ]
    if node.parent is not None:
        parent = node.parent
        x, y = node.parent_xy(0, 1)
        if node.sign == parent.sign:
            # Continue inward to the parent's central ridge, then its extremum.
            path.append(
                sample(root, parent.world(x * (1 - t), y + 0 * t, twist), twist)
            )
            path.append(
                sample(root, parent.world(t * 0, y + (INNER - y) * t, twist), twist)
            )
        else:
            # The first valley opens outward onto the submerged continental edge.
            path.append(
                sample(
                    root, parent.world(x + (node.side - x) * t, y + 0 * t, twist), twist
                )
            )
            assert path[-1][-1] < SEA
    else:
        assert threshold < SEA < node.scale * TOP
    route = node.sign * np.concatenate(path)
    assert abs(ring.max() - threshold) < 1e-10
    assert abs(route.min() - threshold) < 1e-10
    assert route[-1] > threshold
    return max(errors)


def render(levels):
    size = 360
    image = Image.new("RGB", (3 * size, size + 48), "#171e27")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    u, v = np.meshgrid(np.linspace(-1, 1, size), np.linspace(1, -1, size))
    root = levels[0][0]
    for i, (node, title) in enumerate(
        zip(
            [root, *root.children],
            ["Continent", "Valley in local coordinates", "Ridge in local coordinates"],
            strict=True,
        )
    ):
        horizontal = u if i else u + 0.8 * SCALE * v / WIDTH
        xyz = node.world(horizontal.ravel(), v.ravel(), 0.8)
        h = sample(root, xyz, 0.8).reshape(u.shape)
        level = (h - node.center) / node.scale
        dy, dx = np.gradient(level)
        light = np.clip(1 + 9 * (dy - dx), 0.45, 1.25)
        colors = np.array(
            [[55, 88, 77], [148, 164, 106], [192, 156, 105], [242, 235, 216]]
        )
        stops = [-1, 1, 1.9, TOP] if node.sign > 0 else [-TOP, -1.9, -1, 1]
        tone = np.stack([np.interp(level, stops, c) for c in colors.T], axis=-1)
        tone *= light[..., None]
        tone[np.mod(level * 12, 1) < 0.07] *= 0.75
        tone[h < SEA] = [37, 79, 108]
        if i:
            tone[u * u + v * v > 1] = [23, 30, 39]
        image.paste(Image.fromarray(tone.clip(0, 255).astype("uint8")), (size * i, 48))
        draw.text((size * i + 12, 14), title, fill="white", font=font)
    image.save(Path(__file__).with_name("recursive.png"))


if __name__ == "__main__":
    for seed in (7, 42, 123):
        levels = grow(seed)
        root = levels[0][0]
        for twist in (0, 0.8, 2.0):
            errors = [verify(root, node, twist) for level in levels for node in level]
            print(
                f"{seed=} {twist=} pairs={len(errors)} max height error={max(errors):.2e}"
            )
        if seed == 42:
            render(levels)
