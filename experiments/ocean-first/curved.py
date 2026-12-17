"""Run: uv run --with pillow python experiments/ocean-first/curved.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recursive import INNER, PASS, SCALE, SPILL, TOP, WIDTH, grow, verify


# The same along-slope span and relief in all three variants. The across-slope
# coordinate is longitude; the along-slope coordinate is Cartesian z.
LENGTH = 0.16
OFFSET = 0.18
SHAPES = (
    ("Round", LENGTH, False),
    ("Elongated", LENGTH / 5, False),
    ("Curved", LENGTH / 5, True),
)


def bend(t, phases):
    # Fix the feature origin. Bound the displacement independently of seed.
    return (
        0.055 * np.sin(3.8 * t)
        + 0.025 * (1 - np.cos(4 * t))
        + sum(
            a * (np.sin(k * t + p) - np.sin(p))
            for a, k, p in zip((0.012, 0.005, 0.002), (9, 19, 38), phases, strict=True)
        )
    )


def longitude(sign, u, v, width, curved, phases):
    return -sign * OFFSET + width * u + (sign * bend(v, phases) if curved else 0)


def terrain(root, phases, shape, lon, z):
    _, width, curved = shape
    h = z.copy()
    for sign in (1, -1):
        v = sign * z / LENGTH
        u = (lon - longitude(sign, 0, v, width, curved, phases)) / width
        active = u * u + v * v < 1
        if active.any():
            h[active] = sign * (LENGTH / SCALE) * root.height(u[active], v[active])
    return h


def check(levels, phases, shape):
    root = levels[0][0]
    _, width, curved = shape
    if curved:
        assert width + 0.055 + 2 * (0.025 + 0.012 + 0.005 + 0.002) < OFFSET
    else:
        assert width < OFFSET
    errors = []
    t = np.linspace(0, 2 * np.pi, 129)
    for sign in (1, -1):
        for level in levels:
            for node in level:
                # Carry the extrema, saddle rings and escape segments through
                # the inverse coordinate change, then query the final surface.
                u = np.r_[0.0, 0.0, PASS * np.sin(t), np.zeros_like(t)]
                v = np.r_[
                    INNER,
                    PASS,
                    PASS * np.cos(t),
                    np.linspace(INNER, PASS, 65),
                    np.linspace(PASS, 1, 65)[1:],
                ]
                x, y, z = node.world(u, v, 0).T
                a, b = np.arctan2(y, x) / WIDTH, z / SCALE
                lon = longitude(sign, a, b, width, curved, phases)
                h = terrain(root, phases, shape, lon, sign * b * LENGTH)
                f = (sign * h * (SCALE / LENGTH) - node.center) * node.sign / node.scale
                errors.append(max(abs(f[0] - TOP), abs(f[1] - SPILL)))
                assert abs(f[2 : 2 + len(t)].max() - SPILL) < 1e-8
                assert abs(f[2 + len(t) :].min() - SPILL) < 1e-8
        # Bending moves both edges equally at each cross-section.
        v = np.linspace(-0.99, 0.99, 201)
        edge = np.sqrt(1 - v * v)
        left, right = (
            longitude(sign, side * edge, v, width, curved, phases) for side in (-1, 1)
        )
        assert np.allclose(right - left, 2 * width * edge)
        for boundary in (left, right):
            z = sign * v * LENGTH
            assert np.allclose(
                terrain(root, phases, shape, boundary, z), z, atol=1e-12, rtol=0
            )
    assert max(errors) < 1e-8
    return max(errors)


def shade(h, spacing, contours):
    dy, dx = np.gradient(h, spacing)
    light = (1 + 0.35 * dx + 0.28 * dy) / np.sqrt(1 + 0.16 * (dx * dx + dy * dy))
    palette = np.array(
        [
            [40, 68, 83],
            [65, 112, 119],
            [100, 145, 127],
            [169, 183, 130],
            [198, 169, 115],
            [172, 133, 99],
            [218, 203, 179],
            [254, 250, 235],
        ]
    )
    stops = [-0.44, -0.23, -0.09, 0.0, 0.12, 0.22, 0.34, 0.43]
    rgb = np.stack([np.interp(h, stops, channel) for channel in palette.T], axis=-1)
    rgb *= np.clip(0.57 + 0.44 * light, 0.38, 1.35)[..., None]
    if contours:
        band = abs((h + 0.02) % 0.04 - 0.02)
        rgb *= (
            1 - 0.24 * np.clip(1 - band / (spacing * np.hypot(dx, dy) + 1e-12), 0, 1)
        )[..., None]
    return rgb.clip(0, 255).astype(np.uint8)


def render(root, phases):
    # Display samples only. No connectivity or terrain data comes from pixels.
    bg = (20, 31, 39)
    image = Image.new("RGB", (1200, 710), bg)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)
    for i, shape in enumerate(SHAPES):
        lon, z = np.meshgrid(
            np.linspace(-0.36, 0.36, 1164), np.linspace(0.20, -0.20, 648)
        )
        h = terrain(root, phases, shape, lon, z)
        tile = Image.fromarray(shade(h, 0.72 / 1163, True))
        image.paste(
            tile.resize((388, 216), Image.Resampling.LANCZOS), (10 + 396 * i, 48)
        )
        draw.text((12 + 396 * i, 14), shape[0], font=font, fill="white")
    draw.text((12, 284), "Curved ridge   /   oblique view", font=font, fill="white")
    draw.text(
        (1185, 286),
        "Seed 42    /    same elevation field",
        font=small,
        anchor="ra",
        fill="#b8cad2",
    )
    # Orthographic projection along longitude, drawing nearer rows last.
    width, height = 2360, 752
    z, lon = np.meshgrid(
        np.linspace(-0.194, 0.194, width), np.linspace(-0.355, -0.005, 1150)
    )
    h = terrain(root, phases, SHAPES[-1], lon, z)
    rgb = shade(h, 0.388 / width, False)
    rows = np.rint(105 + (lon + 0.355) * 1530 - h * 480).astype(int)
    view = np.full((height, width, 3), bg, dtype=np.uint8)
    cols = np.arange(width)
    assert rows.min() >= 0 and rows.max() < height
    front = np.full((height, width), -1, dtype=np.int32)
    np.maximum.at(front, (rows, cols), np.arange(len(rows))[:, None])
    np.maximum.accumulate(front, axis=0, out=front)
    visible = (front >= 0) & (np.arange(height)[:, None] <= rows[-1])
    view[visible] = rgb[front, cols][visible]
    image.paste(
        Image.fromarray(view).resize((1180, 376), Image.Resampling.LANCZOS), (10, 324)
    )
    image.save(Path(__file__).with_name("curved.png"))


if __name__ == "__main__":
    for seed in (7, 42, 123):
        levels = grow(seed)
        root = levels[0][0]
        phases = np.random.default_rng(seed).uniform(0, 2 * np.pi, 3)
        for level in levels:
            for node in level:
                verify(root, node, 0)
        for shape in SHAPES:
            error = check(levels, phases, shape)
            print(seed, shape[0], "maximum normalized height error", f"{error:.2e}")
        if seed == 42:
            render(root, phases)
