"""Run: uv run python experiments/ocean-first/insertion.py"""

from math import atan2, cos, hypot, pi, sin, sqrt

import numpy as np

from topology import (
    Components,
    HEIGHT_TOL,
    POSITION_TOL,
    classify,
    discover,
    tangent,
    unit,
)


# Longitude strips have gaps, so a point is in at most one insertion.
COUNT = 12
WIDTH = 0.24
POLE = np.array([0.0, 0.0, 1.0])
INNER = (3 - sqrt(5)) / 4


def direction(lon, z):
    radius = sqrt(1 - z * z)
    return np.array([radius * cos(lon), radius * sin(lon), z])


def profile(r):
    # Derivative -8r(1-r)^2; value and first two derivatives vanish at 1.
    return (2 / 3) * (1 - r) ** 3 * (1 + 3 * r)


def surface(signs, scales):
    def sample(p):
        x, y, z = p
        if abs(z) >= 0.65:
            return z, POLE
        angle = atan2(y, x) * COUNT / (2 * pi)
        sector = round(angle)
        i = sector % COUNT
        sign = signs[i]
        scale = scales[i]
        u = (angle - sector) * (2 * pi / COUNT) / WIDTH
        v = z / scale
        r = hypot(u, v)
        if not sign or r >= 1:
            return z, POLE
        factor = -8 * sign * (1 - r) ** 2
        da = scale * factor * u / (WIDTH * (x * x + y * y))
        gradient = np.array([-y * da, x * da, 1 + factor * v])
        return z + sign * scale * profile(r), gradient

    return sample


def rotate(p, angle):
    x, y, z = p
    c, s = cos(angle), sin(angle)
    return np.array([c * x - s * y, s * x + c * y, z])


def warped(base, strength):
    def sample(p):
        angle = strength * p[2]
        q = rotate(p, angle)
        h, g = base(q)
        grad = rotate(g, -angle)
        grad[2] += strength * (q[0] * g[1] - q[1] * g[0])
        return h, grad

    return sample


def predictions(signs, scales, strength):
    yield -POLE, -1, 0
    yield POLE, 1, 2
    for i, sign in enumerate(signs):
        if not sign:
            continue
        for r, index in ((INNER, 1 + sign), (0.5, 1)):
            z = sign * scales[i] * r
            longitude = 2 * pi * i / COUNT - strength * z
            yield direction(longitude, z), z + sign * scales[i] * profile(r), index


def check_links(sample, roots, expected):
    # Water descends the field; land descends its negative. Each new component
    # joins the polar background at its own saddle, not another local extremum.
    for sign in (-1, 1):

        def oriented(p):
            h, g = sample(p)
            return -sign * h, -sign * g

        critical = roots if sign == -1 else [classify(oriented, c.point) for c in roots]
        graph = Components(oriented, critical)
        pole = sign * POLE
        for (point, _, index), (_, spill, _) in zip(
            expected[2::2], expected[3::2], strict=True
        ):
            if index != 1 + sign:
                continue
            level = -sign * spill
            for offset in (-1e-8, 0, 1e-8):
                a, b = graph.labels([point, pole], level + offset)
                assert min(a, b) >= 0 and (a == b) == (offset > 0), (
                    point,
                    level,
                    offset,
                    a,
                    b,
                )


def verify(sample, expected, roots):
    errors = []
    for p, h, index in expected:
        value, grad = tangent(sample, p)
        assert abs(value - h) < HEIGHT_TOL and np.linalg.norm(grad) < 1e-12
        assert classify(sample, p).index == index
        matches = [c for c in roots if np.linalg.norm(p - c.point) < POSITION_TOL]
        if matches:
            assert len(matches) == 1 and matches[0].index == index
            assert abs(matches[0].height - h) < HEIGHT_TOL
            errors.append(np.linalg.norm(matches[0].point - p))
    assert len(errors) == len(roots), "unexpected critical point"
    return len(expected) - len(errors), max(errors)


def main():
    for seed in (7, 42, 123):
        rng = np.random.default_rng(seed)
        scales = rng.uniform(0.42, 0.64, COUNT)
        signs = rng.permutation([-1] * 7 + [1] * 5)
        starts = [unit(p) for p in rng.normal(size=(48, 3))]
        # Independent, evenly distributed directions without edges or adjacency.
        dense = [
            direction(i * pi * (3 - sqrt(5)), (2 * i + 1) / 768 - 1) for i in range(768)
        ]
        for name, features, strength in (
            ("base", [0] * COUNT, 0),
            ("basin", [-1] + [0] * 11, 0),
            ("peak", [1] + [0] * 11, 0),
            ("mixed", signs, 0),
            ("twist", signs, 0.8),
            ("strong", signs, 2.0),
        ):
            base = surface(features, scales)
            sample = warped(base, strength) if strength else base
            expected = list(predictions(features, scales, strength))
            for p in starts:
                _, gradient = sample(p)
                delta = 1e-6 * np.eye(3)
                numeric = [(sample(p + d)[0] - sample(p - d)[0]) / 2e-6 for d in delta]
                assert np.allclose(gradient, numeric, atol=1e-8, rtol=1e-7)
            missed, _ = verify(sample, expected, discover(sample, starts))
            roots = discover(sample, dense)
            remaining, error = verify(sample, expected, roots)
            print(
                seed,
                name,
                "expected",
                len(expected),
                "missed at 48",
                missed,
                "unresolved",
                remaining,
                "max error",
                f"{error:.2e}",
                flush=True,
            )
            # Test tracing independently of blind search completeness.
            check_links(sample, [classify(sample, p) for p, _, _ in expected], expected)
            if not remaining:
                check_links(sample, roots, expected)


if __name__ == "__main__":
    main()
