"""A quadratic on the unit sphere plus two independent linear XYZ fields."""

import numpy as np
from scipy.optimize import brentq

AXES = np.array([-1.0, 0.0, 1.0])
START = np.array([1.6, 0.18, 0.22])
MIDDLE = np.array([0.11, 0.09, 0.15])
END = np.array([0.22, 0.18, 1.6])


def tilt(step):
    return (
        MIDDLE
        + max(0, 40 - step) / 40 * (START - MIDDLE)
        + max(0, step - 40) / 40 * (END - MIDDLE)
    )


def gap(b, i):
    # Stationarity gives x_j = b_j / (lambda - axis_j). Squared length
    # is strictly convex between consecutive poles, so no pair can hide.
    left, right = AXES[i] + 1e-10, AXES[i + 1] - 1e-10
    center = brentq(lambda s: np.sum(b**2 / (s - AXES) ** 3), left, right)
    return left, center, right


def residual(s, b):
    return np.sum((b / (s - AXES)) ** 2) - 1


def critical(step):
    b = tilt(step)
    roots = [brentq(residual, -4, -1 - 1e-10, args=(b,))]
    for i in range(2):
        left, center, right = gap(b, i)
        if residual(center, b) < 0:
            roots.extend(
                (
                    brentq(residual, left, center, args=(b,)),
                    brentq(residual, center, right, args=(b,)),
                )
            )
    roots.append(brentq(residual, 1 + 1e-10, 4, args=(b,)))
    s = np.array(roots)
    points = b / (s[:, None] - AXES)
    # Restrict the constrained Hessian to two tangent directions.
    _, _, v = np.linalg.svd(points[:, None, :])
    tangent = v[:, 1:, :]
    hessian = (tangent * (AXES - s[:, None, None])) @ tangent.swapaxes(1, 2)
    kinds = np.sum(np.linalg.eigvalsh(hessian) < 0, axis=1)
    return points, kinds


def field(lon, z):
    r = np.sqrt(1 - z * z)
    xyz = np.column_stack((r * np.cos(lon), r * np.sin(lon), z))
    base = (z * z - xyz[:, 0] ** 2) / 2

    def sample(step):
        p, kinds = critical(step)
        b = tilt(step)
        h = 2400 * ((p[:, 2] ** 2 - p[:, 0] ** 2) / 2 + p @ b)
        elevation = 2400 * (base + xyz @ b)
        counts = np.bincount(kinds, minlength=3)
        status = f"Field A {min(step, 40) * 2.5:g}%   Field B {max(0, step - 40) * 2.5:g}%   |   {counts[0]} minima   {counts[1]} passes   {counts[2]} summits"
        return elevation, np.arctan2(p[:, 1], p[:, 0]), p[:, 2], h, kinds, status

    return sample


if __name__ == "__main__":
    from numpy.polynomial import Polynomial

    # Independent check: clear denominators and solve the degree-six polynomial.
    factors = [Polynomial([-a, 1]) ** 2 for a in AXES]
    for step in range(81):
        b = tilt(step)
        p, kinds = critical(step)
        poly = np.prod(factors) - sum(
            b[i] ** 2 * factors[i - 1] * factors[i - 2] for i in range(3)
        )
        roots = poly.roots()
        real = roots[np.abs(roots.imag) < 1e-8].real
        np.testing.assert_allclose(p, b / (real[:, None] - AXES), atol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1, atol=1e-9)
        assert len(p) - 2 * np.count_nonzero(kinds == 1) == 2
    for start in (0, 40):
        for i in range(2):

            def minimum(step):
                b = tilt(step)
                return residual(gap(b, i)[1], b)

            event = brentq(minimum, start, start + 40)
            before, after = [len(critical(event + d)[0]) for d in (-0.001, 0.001)]
            assert after - before == (2 if start == 0 else -2)
            print(f"step {event:.5f}: {before} -> {after} points")
