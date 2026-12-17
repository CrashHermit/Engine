"""Run: uv run --with pillow python experiments/ocean-first/track.py"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq

from properties import KNOTS, POLE, STEP, anomaly, belt, extrema, height, properties

TAU = 2 * np.pi
LEVELS = (-2500, -1500, 0)


def relief(x, stage, fraction):
    # Both anomalies taper by (1-z^2) off the belt. Only z=0 is needed here.
    t, rho, wave = properties(x, 0)
    return height(t, rho + 80 * (1 if stage else fraction) * wave) + (
        400 * fraction * np.cos(9 * x + 0.3) if stage else 0
    )


def derivatives(x, stage):
    # Equatorial slope is p + fraction*q. At a fold both slope and curvature vanish.
    t, dt = belt(x)
    i = np.floor(x / STEP).astype(int) % len(KNOTS)
    ddt = (
        (KNOTS[(i + 1) % len(KNOTS)] - KNOTS[i])
        * 12.5
        * np.cos(np.pi * ((x / STEP) % 1))
    )
    w, dw = anomaly(x)
    ddw = -0.6 * 19**2 * np.cos(19 * x + 0.7) - 0.4 * 31**2 * np.cos(31 * x - 1.2)
    p = (224 + 16 * t) * dt / 3.3
    dp = ((224 + 16 * t) * ddt + 16 * dt**2) / 3.3
    q = -80 * (dt * w + t * dw) / 3.3
    dq = -80 * (ddt * w + 2 * dt * dw + t * ddw) / 3.3
    if stage:
        return p + q, -3600 * np.sin(9 * x + 0.3), dp + dq, -32400 * np.cos(9 * x + 0.3)
    return p, q, dp, dq


def roots(f, grid):
    values = f(grid)
    return [
        brentq(f, grid[i], grid[i + 1], xtol=1e-14)
        for i in np.flatnonzero(values[:-1] * values[1:] < 0)
    ]


def branches(stage, resolution):
    # Between folds and poles of -p/q this curve is monotone. Each retained
    # interval is one critical point's entire lifetime, not a nearest-point match.
    def determinant(x):
        p, q, dp, dq = derivatives(x, stage)
        return dp * q - p * dq

    def fraction(x):
        p, q, _, _ = derivatives(x, stage)
        return -p / q

    grid = np.linspace(0, TAU, resolution + 1)
    # Curvature jumps at knots; never bracket a fold across a jump.
    cuts = roots(lambda x: derivatives(x, stage)[1], grid)
    for i in range(len(KNOTS)):
        cuts += roots(
            determinant,
            np.linspace(
                i * STEP + 1e-12, (i + 1) * STEP - 1e-12, resolution // len(KNOTS) + 1
            ),
        )
    cuts += roots(lambda x: sum(derivatives(x, stage)[:2]), grid)
    cuts += (
        roots(lambda x: derivatives(x, stage)[0], grid)
        if stage
        else list(STEP * np.arange(len(KNOTS)))
    )
    cuts.sort()
    tracks = []
    for left, right in zip(cuts, cuts[1:] + [cuts[0] + TAU], strict=True):
        mid = (left + right) / 2
        if not 0 < fraction(mid) < 1:
            continue
        x = np.linspace(left, right, 201)
        a = fraction(x)
        assert a.min() > -1e-8 and a.max() < 1 + 1e-8
        if a[0] > a[-1]:
            x, a = x[::-1], a[::-1]
        assert np.all(np.diff(a) > 0)
        _, _, dp, dq = derivatives(mid, stage)
        tracks.append((x, a.clip(0, 1), dp + fraction(mid) * dq > 0))
    return tracks


def snapshot(tracks, stage, f):
    # The cyclic order is the adjacency graph: every saddle links its two minima.
    active = []
    for x, a, minimum in tracks:
        if a[0] - 1e-9 <= f <= a[-1] + 1e-9:
            if abs(f - a[0]) < 1e-9 or abs(f - a[-1]) < 1e-9:
                lon = x[0] if abs(f - a[0]) < 1e-9 else x[-1]
            else:

                def slope(lon):
                    p, q, _, _ = derivatives(lon, stage)
                    return p + f * q

                lon = brentq(slope, x[0], x[-1])
            active.append((lon % TAU, minimum))
    lon, low = np.array(sorted(active)).T
    assert np.all(low != np.roll(low, 1))
    h = relief(lon, stage, f)
    assert np.all((h < np.roll(h, 1)) == low)
    counts = []
    for level in LEVELS:
        wet = h < level
        counts.append(int(wet.all()) + np.count_nonzero(wet & ~np.roll(wet, 1)))
    return lon, counts


def main():
    # Minimum d(height)/d(z^2) occurs at a belt thickness endpoint for this
    # concave lower bound. Neither perturbation can create off-belt extrema.
    for t in (KNOTS.min(), KNOTS.max()):
        assert (POLE - t) * (224 + 16 * t) - 80 * POLE > 400 * 3.3
    image = Image.new("RGB", (1100, 760), "#101b28")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)

    def text(x, y, s, color="white"):
        draw.text((x, y), s, color, font)

    text(
        16,
        10,
        "Critical point tracks   /   horizontal position along the warped crust belt (wraps at 360 degrees)",
    )
    text(
        16,
        38,
        "Blue: minimum      Gold: pass      White dot: pair born or lost      Strength increases downward",
        "#bed1e2",
    )
    previous = None
    for stage in (0, 1):
        tracks = branches(stage, 4096)
        fine = branches(stage, 8192)
        np.testing.assert_allclose(
            [a for _, a, _ in tracks], [a for _, a, _ in fine], atol=1e-8
        )
        top = 85 + 270 * stage
        text(12, top + 95, "Thermal" if stage else "Density")
        text(12, top + 120, "0 to 400 m" if stage else "0 to 80 kg/m3")
        for j in range(5):
            y = top + 270 * j / 4
            draw.line((130, y, 1070, y), "#354355")
        for x, a, minimum in tracks:
            points = np.column_stack((130 + 940 * (x % TAU) / TAU, top + 270 * a))
            for part in np.split(
                points, np.flatnonzero(abs(np.diff(points[:, 0])) > 470) + 1
            ):
                draw.line(
                    [tuple(p) for p in part], "#52c9ff" if minimum else "#ffbe59", 2
                )
            for j in (0, -1):
                if 1e-8 < a[j] < 1 - 1e-8:
                    draw.circle(tuple(points[j]), 3, "white")
        for j, kind in ((0, "birth"), (-1, "loss")):
            events = sorted(
                a[j] for _, a, minimum in tracks if minimum and 1e-8 < a[j] < 1 - 1e-8
            )
            print(stage, kind, np.round(np.array(events) * (400 if stage else 80), 3))
        history = []
        for f in np.linspace(0, 1, 41):
            lon, counts = snapshot(tracks, stage, f)
            if f == 0 and previous is not None:
                np.testing.assert_allclose(lon, previous, atol=1e-8)
            if not stage and f in (0, 0.25, 1):
                expected, pools = extrema(80 * f, 8192)
                np.testing.assert_allclose(
                    np.sort((expected + 0.01) % TAU),
                    np.sort((lon + 0.01) % TAU),
                    atol=1e-8,
                )
                assert counts[-1] == pools
            if f in (0, 0.25, 0.5, 0.75, 1):
                print(stage, f, len(lon) // 2, counts)
            history.append(counts)
            previous = lon
        text(
            16 + stage * 540,
            650,
            ("Density only" if not stage else "Full density + thermal uplift")
            + "   /   connected regions",
        )
        for j, level in enumerate(LEVELS):
            values = [row[j] for row in history]
            sequence = [v for k, v in enumerate(values) if not k or v != values[k - 1]]
            text(
                16 + stage * 540,
                677 + 24 * j,
                f"{level:5} m:   " + "  >  ".join(map(str, sequence)),
                "#bed1e2",
            )
    image.save(Path(__file__).with_suffix(".png"))


if __name__ == "__main__":
    main()
