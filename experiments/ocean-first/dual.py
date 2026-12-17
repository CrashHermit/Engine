"""Graph-first relief on a spherical Voronoi diagram and its Delaunay dual."""

from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull

from provinces import SEEDS


def normalize(p):
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def sites(rng):
    # Keep the triangles acute so each spherical circumcenter is inside its face.
    phi = (1 + np.sqrt(5)) / 2
    corners = np.array(
        [np.roll([0, x, y], k) for k in range(3) for x in (-1, 1) for y in (-phi, phi)]
    )
    faces = ConvexHull(corners).simplices
    edges = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2), axis=0
    )
    a, b = corners[edges].transpose(1, 0, 2)
    p = normalize(
        np.vstack((corners, 2 * a + b, a + 2 * b, corners[faces].sum(axis=1)))
    )
    return normalize(p + 0.014 * normalize(rng.normal(size=p.shape)))


class Dual:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        peaks = sites(rng)
        hull = ConvexHull(peaks)
        self.faces = hull.simplices
        valleys = hull.equations[:, :3]
        self.normals = valleys / -hull.equations[:, 3:]
        self.inverse = np.linalg.inv(peaks[self.faces])
        self.centers = np.einsum("ij,ijk->ik", valleys, self.inverse)
        self.centers /= self.centers.sum(axis=1, keepdims=True)
        assert self.centers.min() > 0
        # Each shared side has two endpoints on each network.
        adjacent = {}
        for i, face in enumerate(self.faces):
            for edge in combinations(sorted(face), 2):
                adjacent.setdefault(edge, []).append(i)
        self.ridges = np.array(list(adjacent))
        self.channels = np.array(list(adjacent.values()))
        self.midpoints = normalize(peaks[self.ridges].sum(axis=1))
        self.peaks, self.valleys = peaks, valleys
        self.edge_id = np.zeros((len(peaks), len(peaks)), dtype=int)
        a, b = self.ridges.T
        self.edge_id[a, b] = self.edge_id[b, a] = np.arange(len(a))

        # Competition is on the generator graph, before any terrain queries.
        i, j = self.channels.T
        distance = np.arccos((valleys[i] * valleys[j]).sum(axis=1))
        resistance = rng.uniform(0.55, 1.45, len(i))
        graph = csr_matrix((distance * resistance, (i, j)), shape=(len(valleys),) * 2)
        self.outlet = rng.integers(len(valleys))
        cost, self.parent = dijkstra(
            graph, directed=False, indices=self.outlet, return_predecessors=True
        )
        self.route = (self.parent[i] == j) | (self.parent[j] == i)
        self.bed = (cost - np.quantile(cost, 0.65)) * 2100
        # A routed crossing is regular, not a saddle. The two ridge arms
        # terminate there. Every unused crossing is a pass between catchments.
        self.crossing = np.where(
            self.route,
            (self.bed[i] + self.bed[j]) / 2,
            np.maximum(self.bed[i], self.bed[j]) + rng.uniform(90, 340, len(i)),
        )
        self.summit = np.full(len(peaks), -np.inf)
        np.maximum.at(self.summit, a, self.crossing)
        np.maximum.at(self.summit, b, self.crossing)
        self.summit += rng.uniform(250, 850, len(peaks))

    def elevation(self, xyz):
        # Radially project onto the generator hull. A ray from the junction
        # to the face boundary interpolates the two shared edge profiles.
        result = np.empty(len(xyz))
        for start in range(0, len(xyz), 8192):
            p = xyz[start : start + 8192]
            face = (p @ self.normals.T).argmax(axis=1)
            w = np.einsum("ij,ijk->ik", p, self.inverse[face])
            w /= w.sum(axis=1, keepdims=True)
            center = self.centers[face]
            t = (w / center).min(axis=1)
            w -= t[:, None] * center
            row = np.arange(len(p))
            _, mid, top = w.argsort(axis=1).T
            high = self.faces[face, top]
            edge = self.edge_id[high, self.faces[face, mid]]
            shoulder = w[row, mid]
            result[start : start + len(p)] = (
                t * self.bed[face]
                + 2 * shoulder * self.crossing[edge]
                + (w[row, top] - shoulder) * self.summit[high]
            )
        return result

    def paths(self, ridge):
        nodes, edges = (
            (self.peaks, self.ridges) if ridge else (self.valleys, self.channels)
        )
        ends = nodes[edges].reshape(-1, 3)
        mid = self.midpoints.repeat(2, axis=0)
        t = np.linspace(0, 1, 32)[None, :, None]
        return normalize((1 - t) * ends[:, None] + t * mid[:, None])


if __name__ == "__main__":
    for seed in SEEDS:
        world = Dual(seed)
        route = world.route
        assert route.sum() == len(world.valleys) - 1
        assert len(world.peaks) - (~route).sum() + 1 == 2
        upstream = np.arange(len(world.valleys)) != world.outlet
        assert np.all(world.bed[upstream] > world.bed[world.parent[upstream]])
        for ridge in (False, True):
            paths = world.paths(ridge)
            h = world.elevation(paths.reshape(-1, 3)).reshape(len(route), 2, -1)
            expected = (
                world.summit[world.ridges] if ridge else world.bed[world.channels]
            )
            np.testing.assert_allclose(h[:, :, 0], expected, atol=1e-8)
            np.testing.assert_allclose(
                h[:, :, -1], world.crossing[:, None].repeat(2, axis=1), atol=1e-8
            )
            delta = np.diff(h, axis=2)
            if ridge:
                assert np.all(delta < 0)
            else:
                assert np.all(delta[~route] > 0)
                assert np.all(np.sort(delta[route], axis=1)[:, 0] < 0)
                assert np.all(np.sort(delta[route], axis=1)[:, 1] > 0)
        print(
            seed,
            len(world.peaks),
            "highs",
            (~route).sum(),
            "passes",
            route.sum(),
            "routes",
            (world.bed > 0).sum(),
            "dry junctions",
        )
