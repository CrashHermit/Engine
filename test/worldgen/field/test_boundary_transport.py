import numpy as np

from src.worldgen.field.boundary_motion import BoundaryMotionField
from src.worldgen.field.boundary_transport import TransportedBoundaryVectorField
from src.worldgen.field.boundary_vector import BoundaryVectorField
from src.worldgen.field.differential import VectorHessianSample, VectorSample
from src.worldgen.field.motion import RegionRotationField
from src.worldgen.field.region_influence import (
    RegionInfluenceConfig,
    RegionInfluenceField,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.field.voronoi import VoronoiField3D


class PolynomialMap:
    def __init__(self, matrix=None, quadratic=0.0, cubic=0.0):
        self.matrix = np.eye(3) if matrix is None else np.asarray(matrix, dtype=float)
        self.quadratic = quadratic
        self.cubic = cubic

    def sample(self, points):
        points = np.asarray(points, dtype=np.float64)
        values = points @ self.matrix.T
        values[:, 0] += (
            self.quadratic * points[:, 1] ** 2 + self.cubic * points[:, 1] ** 3
        )
        return values

    def sample_with_jacobian(self, points):
        points = np.asarray(points, dtype=np.float64)
        jacobians = np.broadcast_to(self.matrix, (len(points), 3, 3)).copy()
        jacobians[:, 0, 1] += (
            2 * self.quadratic * points[:, 1] + 3 * self.cubic * points[:, 1] ** 2
        )
        return VectorSample(self.sample(points), jacobians)

    def sample_with_hessian(self, points):
        first = self.sample_with_jacobian(points)
        hessians = np.zeros((len(points), 3, 3, 3))
        hessians[:, 0, 1, 1] = 2 * self.quadratic + 6 * self.cubic * points[:, 1]
        return VectorHessianSample(first.values, first.jacobians, hessians)

    def sample_with_third_derivatives(self, points):
        second = self.sample_with_hessian(points)
        thirds = np.zeros((len(points), 3, 3, 3, 3))
        thirds[:, 0, 1, 1, 1] = 6 * self.cubic
        from src.worldgen.field.differential import VectorThirdDerivativeSample

        return VectorThirdDerivativeSample(
            second.values, second.jacobians, second.hessians, thirds
        )


def _fields(transform):
    partition = VoronoiField3D(np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    regions = RegionInfluenceField(partition, RegionInfluenceConfig(0.8))
    overlap = RegionOverlapField(regions)
    rotation = RegionRotationField(
        partition,
        np.array([[0.2, -0.1, 0.3], [-0.1, 0.4, 0.2]]),
    )
    raw = BoundaryVectorField(overlap, rotation)
    transported = TransportedBoundaryVectorField(raw, transform)
    return BoundaryMotionField(raw), BoundaryMotionField(transported), transported


def test_identity_transport_reproduces_raw_pairs_and_motion():
    raw, transported, field = _fields(PolynomialMap())
    points = np.array([[0.03, 0.12, -0.2], [0.0, 0.0, 0.0], [3.0, 0, 0]])
    raw_sample = raw.vectors.sample(points)
    mapped_sample = transported.vectors.sample(points)
    for name in (
        "query_indices",
        "region_pairs",
        "influence",
        "plane_distance",
        "normals",
        "vectors",
    ):
        np.testing.assert_array_equal(
            getattr(raw_sample, name), getattr(mapped_sample, name)
        )
    raw_motion = raw.sample_with_gradient(points)
    mapped_motion = transported.sample_with_gradient(points)
    np.testing.assert_allclose(
        raw_motion.opening_gradients, mapped_motion.opening_gradients
    )
    np.testing.assert_allclose(
        raw_motion.shear_gradients, mapped_motion.shear_gradients
    )
    empty = field.sample_with_jacobian(np.empty((0, 3)))
    assert empty.sample.vectors.shape == (0, 2, 3)
    assert empty.normal_jacobians.shape == (0, 3, 3)


def test_affine_transport_maps_vectors_and_covectors_with_invariant_opening_sign():
    matrix = np.array([[1.4, 0.25, 0.0], [0.0, 0.8, 0.1], [0.0, 0.0, 1.2]])

    raw, transported, _ = _fields(PolynomialMap(matrix=matrix))
    points = np.array([[0.03, 0.12, -0.2]])
    raw_pairs = raw.vectors.sample(points)
    world_pairs = transported.vectors.sample(points)
    expected_vectors = np.einsum("ab,nib->nia", matrix, raw_pairs.vectors)
    expected_normals = np.linalg.solve(matrix.T, raw_pairs.normals.T).T
    expected_normals /= np.linalg.norm(expected_normals, axis=1, keepdims=True)
    np.testing.assert_allclose(world_pairs.vectors, expected_vectors)
    np.testing.assert_allclose(world_pairs.normals, expected_normals)
    raw_opening = np.sum(
        (raw_pairs.vectors[:, 1] - raw_pairs.vectors[:, 0]) * raw_pairs.normals,
        axis=1,
    )
    world_opening = np.sum(
        (world_pairs.vectors[:, 1] - world_pairs.vectors[:, 0]) * world_pairs.normals,
        axis=1,
    )
    np.testing.assert_array_equal(np.sign(raw_opening), np.sign(world_opening))


def test_nonuniform_transport_includes_normal_jacobians_in_motion_gradients():
    raw, transported, _ = _fields(PolynomialMap(quadratic=0.2, cubic=0.05))
    point = np.array([[0.03, 0.12, -0.2]])
    source = raw.sample(point)
    world = transported.sample(point)
    np.testing.assert_array_equal(np.sign(source.opening), np.sign(world.opening))
    derivative = transported.sample_with_gradient(point)
    assert np.linalg.norm(derivative.normal_jacobians) > 0.0

    step = 1e-6
    for component, analytic in (
        ("opening", derivative.opening_gradients),
        ("shear", derivative.shear_gradients),
    ):
        numerical = np.empty_like(analytic)
        for axis in range(3):
            offset = np.zeros_like(point)
            offset[0, axis] = step
            positive = getattr(transported.sample(point + offset), component)
            negative = getattr(transported.sample(point - offset), component)
            numerical[:, axis] = (positive - negative) / (2.0 * step)
        np.testing.assert_allclose(analytic, numerical, rtol=2e-5, atol=2e-7)


def test_nonlinear_vector_and_normal_hessians_match_gradient_differences():
    _, _, transported = _fields(PolynomialMap(quadratic=0.2, cubic=0.05))
    points = np.array([[0.03, 0.12, -0.2]])
    sample = transported.sample_with_hessian(points)
    for values in (sample.hessians, sample.normal_hessians):
        np.testing.assert_allclose(values, np.swapaxes(values, -1, -2), atol=1e-12)
        assert np.isfinite(values).all()
    step = 1e-5
    for axis in range(3):
        offset = np.zeros_like(points)
        offset[0, axis] = step
        positive = transported.sample_with_jacobian(points + offset)
        negative = transported.sample_with_jacobian(points - offset)
        numerical_vectors = (positive.jacobians - negative.jacobians) / (2 * step)
        numerical_normals = (positive.normal_jacobians - negative.normal_jacobians) / (
            2 * step
        )
        np.testing.assert_allclose(
            sample.hessians[..., axis], numerical_vectors, rtol=3e-4, atol=2e-6
        )
        np.testing.assert_allclose(
            sample.normal_hessians[..., axis], numerical_normals, rtol=3e-4, atol=2e-6
        )


def test_transport_preserves_all_junction_pairs_without_caller_region_ids():
    seeds = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0.0, 2.0, 0]])
    partition = VoronoiField3D(seeds)
    regions = RegionInfluenceField(partition, RegionInfluenceConfig(0.5))
    overlap = RegionOverlapField(regions)
    rotation = RegionRotationField(
        partition,
        np.array([[0.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    raw = BoundaryVectorField(overlap, rotation)
    field = TransportedBoundaryVectorField(raw, PolynomialMap())
    point = np.array([[0.0, 0.75, 0.0]])
    raw_sample = raw.sample(point)
    transported_sample = field.sample(point)
    np.testing.assert_array_equal(
        transported_sample.region_pairs, np.array([[0, 1], [0, 2], [1, 2]])
    )
    np.testing.assert_array_equal(transported_sample.vectors, raw_sample.vectors)
