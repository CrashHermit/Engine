"""Run from the repository root: uv run python experiments/ocean-first/topology.py"""

from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm
from scipy.optimize import root
from scipy.spatial.transform import Rotation


HEIGHT_TOL = 1e-10
POSITION_TOL = 1e-6


def unit(p):
    return p / norm(p)


def tangent(sample, p):
    height, g = sample(p)
    return height, g - (p @ g) * p


@dataclass
class Critical:
    point: np.ndarray
    height: float
    index: int  # Number of negative surface Hessian eigenvalues.
    downhill: np.ndarray


def classify(sample, p):
    u = unit(np.cross(p, np.eye(3)[np.argmin(abs(p))]))
    basis = np.column_stack((u, np.cross(p, u)))
    step = 1e-5
    columns = []
    for v in basis.T:
        plus = tangent(sample, unit(p + step * v))[1]
        minus = tangent(sample, unit(p - step * v))[1]
        columns.append(basis.T @ (plus - minus) / (2 * step))
    hessian = np.column_stack(columns)
    values, vectors = np.linalg.eigh((hessian + hessian.T) / 2)
    if min(abs(values)) < 1e-6:
        raise ValueError("Unresolved degenerate critical point")
    return Critical(p, sample(p)[0], int(sum(values < 0)), basis @ vectors[:, 0])


def discover(sample, starts):
    def residual(x):
        p = unit(x)
        # Tangent and radial terms are orthogonal, so both must vanish.
        return tangent(sample, p)[1] + (norm(x) - 1) * p

    found = []
    for start in starts:
        x = root(residual, start, tol=1e-11).x
        if norm(residual(x)) > 1e-9:
            continue
        p = unit(x)
        if all(norm(p - c.point) > POSITION_TOL for c in found):
            found.append(classify(sample, p))
    return found


def descend(sample, p, minima, saddles):
    step = 0.5
    for _ in range(10000):
        nearest = np.inf
        for i, m in enumerate(minima):
            distance = norm(p - m.point)
            if distance < POSITION_TOL:
                return i
            nearest = min(nearest, distance)
        height, g = tangent(sample, p)
        if norm(g) < 1e-8:
            # A query exactly on a submerged saddle can use either branch.
            for s in saddles:
                if norm(p - s.point) < POSITION_TOL:
                    p = unit(s.point + 1e-4 * s.downhill)
                    break
            else:
                raise ValueError("Unresolved stationary point")
            continue
        # A lower endpoint alone can hide a jump over a small basin's rim.
        # Resolve nearby extrema before taking a long downhill step.
        step = min(2 * step, 0.5, min(0.08, nearest * 0.5) / norm(g))
        while step > 1e-14:
            q = unit(p - step * g)
            if sample(q)[0] <= height - 0.1 * step * (g @ g):
                p = q
                break
            step *= 0.5
        else:
            raise ValueError("Unresolved descent step")
    raise ValueError("Descent did not reach a minimum")


class Components:
    def __init__(self, sample, critical):
        self.sample = sample
        self.minima = [c for c in critical if c.index == 0]
        self.saddles = [c for c in critical if c.index == 1]
        self.links = []
        for s in self.saddles:
            a, b = (self.basin(unit(s.point + d * s.downhill)) for d in (-1e-4, 1e-4))
            if a != b:
                self.links.append((s.height, a, b))

    def basin(self, p):
        return descend(self.sample, p, self.minima, self.saddles)

    def labels(self, points, level):
        # Strict sublevel: a pass touching the datum is not an open strait.
        groups = np.arange(len(self.minima))
        for spill, a, b in self.links:
            if spill < level - HEIGHT_TOL:
                groups[groups == groups[b]] = groups[a]
        # Once every minimum belongs to one component, height alone suffices.
        if np.all(groups == groups[0]):
            return np.array(
                [
                    groups[0] if self.sample(p)[0] < level - HEIGHT_TOL else -1
                    for p in points
                ]
            )
        return np.array(
            [
                groups[self.basin(p)] if self.sample(p)[0] < level - HEIGHT_TOL else -1
                for p in points
            ]
        )


def fixture(axis, twist, lift):
    axis = unit(np.array(axis, dtype=float))

    def rotate(p, amount):
        return Rotation.from_rotvec(axis * (amount * (axis @ p)))

    def sample(p):
        rotation = rotate(p, twist)
        q = rotation.apply(p)
        x, _, z = q
        cap = max(0, (-z - 0.6) / 0.4)
        h = -x * x + 0.5 * z + lift * cap**3
        g = np.array([-2 * x, 0, 0.5 - 7.5 * lift * cap**2])
        # Chain rule for the rotation's position-dependent angle.
        grad = rotation.inv().apply(g) + axis * (twist * (g @ np.cross(axis, q)))
        return h, grad

    def world(p):
        return rotate(p, -twist).apply(p)

    return sample, world


def trial(seed, axis, twist, lift):
    field, world = fixture(axis, twist, lift)
    calls = 0

    def sample(p):
        nonlocal calls
        calls += 1
        return field(p)

    def inverted(p):
        h, g = sample(p)
        return -h, -g

    rng = np.random.default_rng(seed)
    starts = [unit(p) for p in rng.normal(size=(48, 3))]
    critical = discover(sample, starts)
    search_calls = calls
    # Independent oracle: on x=0 the lowest crossing is the south pole.
    # The cap keeps dE/dz positive and leaves the minima at z=-1/4.
    a = np.sqrt(15) / 4
    reference = np.array([[-a, 0, -0.25], [a, 0, -0.25], [0, 0, -1], [0, 0, 1]])
    spill = -0.5 + lift
    errors = [
        min(
            (norm(world(p) - c.point) for c in critical if c.index == index),
            default=np.inf,
        )
        for p, index in zip(reference, (0, 0, 1, 2), strict=True)
    ]
    missed = sum(e > POSITION_TOL for e in errors)
    assert not missed and len(critical) == 4, (seed, twist, lift, missed, critical)
    topology = Components(sample, critical)
    assert len(topology.links) == 1
    error = abs(topology.links[0][0] - spill)
    assert error < HEIGHT_TOL
    # Negation preserves stationary locations but reverses the descent paths.
    land = Components(inverted, [classify(inverted, c.point) for c in critical])
    assert len(land.minima) == 1 and not land.links
    build_calls = calls

    probes = list(reference)
    probes.extend(
        unit(np.array([x, y, -1.0]))
        for x, y in ((-0.02, 0), (0.02, 0), (0, 0.0001), (0, 0.002), (0, 0.3))
    )
    probes.extend(unit(p) for p in rng.normal(size=(12, 3)))
    points = np.array([world(p) for p in probes])
    x, _, z = np.array(probes).T
    heights = -(x**2) + z / 2 + lift * np.maximum(0, (-z - 0.6) / 0.4) ** 3
    order = rng.permutation(len(points))
    for level in (spill - 1e-8, spill, spill + 1e-8, -0.48):
        exposed = land.labels(points, -level)
        assert np.array_equal(exposed == 0, heights > level + HEIGHT_TOL)
        assert np.array_equal(exposed[order], land.labels(points[order], -level))
        labels = topology.labels(points, level)
        assert np.array_equal(labels[order], topology.labels(points[order], level))
        assert np.array_equal(labels >= 0, heights < level - HEIGHT_TOL)
        marine = (heights < level - HEIGHT_TOL) & ((x < 0) | (level > spill))
        assert np.array_equal(labels == labels[0], marine), (
            seed,
            twist,
            lift,
            level,
            labels,
            marine,
        )
    return missed, max(errors), error, search_calls, build_calls, calls - build_calls


def main():
    print(
        "case missed max_position_error max_spill_error mean_calls: roots build_including_roots queries"
    )
    for name, axis, twist, lift in (
        ("base", (0, 0, 1), 0, 0),
        ("twist-x", (1, 0, 0), 1.5, 0),
        ("tilted", (1, 2, -1), -2, 0),
        ("blocked", (1, 2, -1), -2, 0.04),
    ):
        results = np.array([trial(seed, axis, twist, lift) for seed in (7, 42, 123)])
        print(
            name,
            int(results[:, 0].sum()),
            *results[:, 1:3].max(axis=0),
            *results[:, 3:].mean(axis=0).round().astype(int),
        )


if __name__ == "__main__":
    main()
