"""Run: uv run --with pillow python experiments/ocean-first/properties.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq

# Alternating thin and thick provinces along a great circle, in km.
KNOTS = np.array([7, 28, 16, 24, 10, 29, 20, 26, 9, 21])
POLE = 43
STEP = 2 * np.pi / len(KNOTS)
AMPLITUDES = (0, 20, 80)


def coordinates(lon, z, seed, strength=1):
    # Invertible twists preserve both topology and area, as in planet-water.py.
    r = np.sqrt(1 - z**2)
    x, y = r * np.cos(lon), r * np.sin(lon)
    rng = np.random.default_rng(seed)
    for k in (3, 4, 6, 9, 16, 31, 60):
        a = strength * 1.25 / k * np.sin(k * x + rng.uniform(0, 2 * np.pi))
        c, s = np.cos(a), np.sin(a)
        x, y, z = y * s + z * c, y * c - z * s, -x
    return np.arctan2(y, x), z


def belt(lon):
    u = lon / STEP
    i = np.floor(u).astype(int) % len(KNOTS)
    delta = KNOTS[(i + 1) % len(KNOTS)] - KNOTS[i]
    a = np.pi * (u % 1)
    return KNOTS[i] + delta * (1 - np.cos(a)) / 2, delta * np.pi / (2 * STEP) * np.sin(
        a
    )


def anomaly(lon):
    a, b = 19 * lon + 0.7, 31 * lon - 1.2
    return 0.6 * np.cos(a) + 0.4 * np.cos(b), -11.4 * np.sin(a) - 12.4 * np.sin(b)


def properties(lon, z):
    base, _ = belt(lon)
    thickness = base + (POLE - base) * z**2
    density = 3020 - 8 * (thickness - 7)
    return thickness, density, (1 - z**2) * anomaly(lon)[0]


def height(thickness, density):
    # Dry Airy columns, kg/m3 and km to meters. Fixed datum, no water load.
    return thickness * (3300 - density) / 3.3 - 4400


def extrema(amplitude, count):
    # Height increases toward both poles. Only the equator needs a root search.
    def slope(lon):
        t, dt = belt(lon)
        wave, dw = anomaly(lon)
        return (224 + 16 * t - amplitude * wave) * dt - amplitude * t * dw

    x = np.linspace(0.123 * STEP, 2 * np.pi + 0.123 * STEP, count + 1)
    rising = slope(x) > 0
    changes = np.flatnonzero(rising[:-1] != rising[1:])
    roots = np.array([brentq(slope, x[i], x[i + 1]) for i in changes])
    t, rho, wave = properties(roots, 0)
    h = height(t, rho + amplitude * wave)
    # Each downward crossing of the datum starts a distinct sublevel component.
    below = h < 0
    pools = np.count_nonzero(below & ~np.roll(below, 1)) + int(below.all())
    return roots, pools


def paint(values, stops, colors):
    channels = np.array([list(bytes.fromhex(c)) for c in colors]).T
    return Image.fromarray(
        np.stack([np.interp(values, stops, c) for c in channels], -1).astype("uint8")
    )


def main():
    # Lower bound on 3.3 * dh/d(z^2), including the adverse anomaly gradient.
    a = max(AMPLITUDES)
    assert (POLE - KNOTS.max()) * (224 + 16 * KNOTS.min() - a) > POLE * a
    w, h = 600, 300
    lon = np.pi * (2 * (np.arange(w) + 0.5) / w - 1)
    z = 1 - 2 * (np.arange(h)[:, None] + 0.5) / h
    t, rho, wave = properties(*coordinates(lon, z, 42))
    canvas = Image.new("RGB", (2 * w + 48, 3 * (h + 68) + 62), "#101a24")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=21)
    small = ImageFont.load_default(size=16)
    draw.text(
        (16, 10),
        "CRUST  /  Seed 42     |     Equal area     |     Blue = below datum, not necessarily ocean",
        "#deebf5",
        title,
    )

    def panel(i, name, caption, values, stops, colors):
        x, y = 16 + (i % 2) * (w + 16), 48 + (i // 2) * (h + 68)
        draw.text((x, y), name, "white", title)
        canvas.paste(paint(values, stops, colors), (x, y + 30))
        draw.text((x, y + h + 36), caption, "#bdcedd", small)

    material = ["38285c", "316c97", "42b2a5", "f0d382", "fff6d5"]
    panel(
        0,
        "01   Crust thickness",
        "Purple: 7 km     /     Teal: 25 km     /     Cream: 43 km",
        t,
        [7, 16, 25, 34, 43],
        material,
    )
    panel(
        1,
        "02   Coupled density",
        "Purple: 2732 kg/m3     /     Teal: 2876     /     Cream: 3020",
        rho,
        [2732, 2804, 2876, 2948, 3020],
        material,
    )
    panel(
        3,
        "04   Independent density anomaly",
        "Blue: -80 kg/m3     /     White: 0     /     Red: +80",
        80 * wave,
        [-80, 0, 80],
        ["1551ac", "f4eee2", "ae2537"],
    )
    baseline = height(t, rho)
    for i, amplitude in zip((2, 4, 5), AMPLITUDES, strict=True):
        roots, pools = extrema(amplitude, 4096)
        fine, fine_pools = extrema(amplitude, 8192)
        np.testing.assert_allclose(roots, fine, atol=1e-10, rtol=0)
        assert pools == fine_pools
        if amplitude == 0:
            np.testing.assert_allclose(roots, STEP * np.arange(1, len(KNOTS) + 1))
        elevation = height(t, rho + amplitude * wave)
        n = len(roots) // 2
        changed = np.mean((baseline < 0) != (elevation < 0))
        print(
            f"{amplitude=:2} {n} minima, {n} passes, {pools} below-datum components, {changed:.2%} switched sides"
        )
        panel(
            i,
            f"0{i + 1}   Elevation   /   density variation +/- {amplitude} kg/m3",
            f"{n} basins     /     {n} passes     /     {pools} below-datum regions     /     {np.mean(elevation < 0):.1%} below",
            elevation,
            [-4000, -2000, -1, 0, 700, 1800, 3500],
            ["10244c", "17639c", "72d5e6", "f3d995", "79985b", "996643", "fff5de"],
        )
    canvas.save(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
