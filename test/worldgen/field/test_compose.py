import numpy as np

from src.worldgen.field.compose import (
    ConstantScalarField,
    ProductScalarField,
    PushforwardVectorField,
    ReparameterizedVectorField,
    ResponseScalarField,
    ScaleScalarField,
    SumScalarField,
    WarpedNormalField,
    WarpedScalarField,
    WarpedVectorField,
)
from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    VectorHessianSample,
    VectorSample,
)


class _NonlinearMap:
    def sample(self, points):
        x, y, z = points.T
        return np.column_stack((x + y * z, y + 0.5 * x**2, z))

    def sample_with_jacobian(self, points):
        x, y, z = points.T
        jacobians = np.zeros((len(points), 3, 3))
        jacobians[:, 0, 0] = 1.0
        jacobians[:, 0, 1] = z
        jacobians[:, 0, 2] = y
        jacobians[:, 1, 0] = x
        jacobians[:, 1, 1] = 1.0
        jacobians[:, 2, 2] = 1.0
        return VectorSample(self.sample(points), jacobians)

    def sample_with_hessian(self, points):
        hessians = np.zeros((len(points), 3, 3, 3))
        hessians[:, 0, 1, 2] = 1.0
        hessians[:, 0, 2, 1] = 1.0
        hessians[:, 1, 0, 0] = 1.0
        differential = self.sample_with_jacobian(points)
        return VectorHessianSample(
            differential.values, differential.jacobians, hessians
        )


class _QuadraticSource:
    def sample(self, points):
        u, v, w = points.T
        return u**2 + 2.0 * v * w

    def sample_with_gradient(self, points):
        u, v, w = points.T
        return ScalarSample(
            self.sample(points), np.column_stack((2.0 * u, 2.0 * w, 2.0 * v))
        )

    def sample_with_hessian(self, points):
        gradients = self.sample_with_gradient(points)
        hessians = np.zeros((len(points), 3, 3))
        hessians[:, 0, 0] = 2.0
        hessians[:, 1, 2] = 2.0
        hessians[:, 2, 1] = 2.0
        return ScalarHessianSample(gradients.values, gradients.gradients, hessians)


class _ZSquaredField:
    def sample(self, points):
        return points[:, 2] ** 2

    def sample_with_gradient(self, points):
        z = points[:, 2]
        return ScalarSample(
            z**2, np.column_stack((np.zeros((len(points), 2)), 2.0 * z))
        )

    def sample_with_hessian(self, points):
        sample = self.sample_with_gradient(points)
        hessians = np.zeros((len(points), 3, 3))
        hessians[:, 2, 2] = 2.0
        return ScalarHessianSample(sample.values, sample.gradients, hessians)


def test_scalar_pullback_includes_coordinate_map_hessian_and_sum_is_unwarped():
    source = _QuadraticSource()
    warped = WarpedScalarField(source, _NonlinearMap())
    total = SumScalarField((warped, _ZSquaredField()))
    points = np.array([[0.7, -0.2, 0.4], [-0.3, 0.5, -0.6]])
    x, y, z = points.T
    u = x + y * z
    v = y + 0.5 * x**2
    w = z
    expected_values = u**2 + 2.0 * v * w + z**2
    sample = total.sample_with_hessian(points)
    np.testing.assert_allclose(sample.values, expected_values)

    mapping = _NonlinearMap().sample_with_hessian(points)
    source_sample = source.sample_with_hessian(mapping.values)
    expected_hessian = np.einsum(
        "nai,nab,nbj->nij",
        mapping.jacobians,
        source_sample.hessians,
        mapping.jacobians,
    ) + np.einsum("na,naij->nij", source_sample.gradients, mapping.hessians)
    expected_hessian[:, 2, 2] += 2.0
    np.testing.assert_allclose(sample.hessians, expected_hessian)
    assert not sample.hessians.flags.writeable
    empty = SumScalarField(()).sample_with_hessian(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.hessians.shape == (0, 3, 3)


class _Shear:
    def sample(self, points):
        matrix = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        return points @ matrix.T

    def sample_with_jacobian(self, points):
        matrix = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        return VectorSample(
            self.sample(points), np.broadcast_to(matrix, (len(points), 3, 3))
        )

    def sample_with_hessian(self, points):
        first = self.sample_with_jacobian(points)
        return VectorHessianSample(
            first.values, first.jacobians, np.zeros((len(points), 3, 3, 3))
        )


class _ConstantVectorField:
    def __init__(self, value):
        self.value = value

    def sample(self, points):
        return np.broadcast_to(self.value, points.shape)

    def sample_with_jacobian(self, points):
        return VectorSample(self.sample(points), np.zeros((len(points), 3, 3)))

    def sample_with_hessian(self, points):
        first = self.sample_with_jacobian(points)
        return VectorHessianSample(
            first.values, first.jacobians, np.zeros((len(points), 3, 3, 3))
        )


def test_vector_and_normal_transport_preserves_tangency_under_shear():
    vectors = WarpedVectorField(_Shear(), _ConstantVectorField([0.0, 1.0, 0.0]))
    normals = WarpedNormalField(_Shear(), _ConstantVectorField([1.0, 0.0, 0.0]))
    points = np.array([[0.2, 0.4, 0.7], [-1.0, 0.0, 0.0]])
    np.testing.assert_allclose(vectors.sample(points), [[-2, 1, 0], [-2, 1, 0]])
    np.testing.assert_allclose(
        normals.sample(points), np.tile([1, 2, 0], (2, 1)) / np.sqrt(5)
    )
    np.testing.assert_allclose(
        np.einsum("ni,ni->n", vectors.sample(points), normals.sample(points)), 0.0
    )


def test_pushforward_and_reparameterized_vectors_keep_distinct_semantics():
    points = np.array([[0.2, -0.4, 0.5]])
    matrix = np.array([[1.0, 0.7, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]])
    source_matrix = np.diag([2.0, 3.0, 4.0])

    class LinearMap:
        def sample(self, query):
            return query @ matrix.T

        def sample_with_jacobian(self, query):
            return VectorSample(
                self.sample(query), np.broadcast_to(matrix, (len(query), 3, 3))
            )

        def sample_with_hessian(self, query):
            first = self.sample_with_jacobian(query)
            return VectorHessianSample(
                first.values, first.jacobians, np.zeros((len(query), 3, 3, 3))
            )

        def sample_with_third_derivatives(self, query):
            from src.worldgen.field.differential import VectorThirdDerivativeSample

            second = self.sample_with_hessian(query)
            return VectorThirdDerivativeSample(
                second.values,
                second.jacobians,
                second.hessians,
                np.zeros((len(query), 3, 3, 3, 3)),
            )

    class LinearVectorField:
        def sample(self, query):
            return query @ source_matrix.T

        def sample_with_jacobian(self, query):
            return VectorSample(
                self.sample(query), np.broadcast_to(source_matrix, (len(query), 3, 3))
            )

        def sample_with_hessian(self, query):
            first = self.sample_with_jacobian(query)
            return VectorHessianSample(
                first.values, first.jacobians, np.zeros((len(query), 3, 3, 3))
            )

    pushed = PushforwardVectorField(LinearMap(), LinearVectorField())
    reparameterized = ReparameterizedVectorField(LinearMap(), LinearVectorField())
    pushed_sample = pushed.sample_with_jacobian(points)
    reparameterized_sample = reparameterized.sample_with_jacobian(points)
    np.testing.assert_allclose(
        pushed_sample.values, points @ source_matrix.T @ matrix.T
    )
    np.testing.assert_allclose(
        reparameterized_sample.values, points @ matrix.T @ source_matrix.T
    )
    np.testing.assert_allclose(
        pushed_sample.jacobians, np.broadcast_to(matrix @ source_matrix, (1, 3, 3))
    )
    np.testing.assert_allclose(
        reparameterized_sample.jacobians,
        np.broadcast_to(source_matrix @ matrix, (1, 3, 3)),
    )
    assert not np.array_equal(pushed_sample.values, reparameterized_sample.values)
    pushed_hessian = pushed.sample_with_hessian(points)
    np.testing.assert_array_equal(pushed_hessian.hessians, np.zeros((1, 3, 3, 3)))


class _PolynomialField:
    def __init__(self, second_linear: bool) -> None:
        self.second_linear = second_linear
        self.calls = [0, 0, 0]

    def sample(self, positions):
        self.calls[0] += 1
        x, y, z = positions.T
        if self.second_linear:
            return 2.0 + x - 3.0 * y + z**2
        return 1.0 + 2.0 * x - y + 3.0 * z**2

    def sample_with_gradient(self, positions):
        self.calls[1] += 1
        x, y, z = positions.T
        if self.second_linear:
            values = 2.0 + x - 3.0 * y + z**2
            gradients = np.column_stack(
                (np.ones(len(x)), -3.0 * np.ones(len(x)), 2.0 * z)
            )
        else:
            values = 1.0 + 2.0 * x - y + 3.0 * z**2
            gradients = np.column_stack(
                (2.0 * np.ones(len(x)), -np.ones(len(x)), 6.0 * z)
            )
        return ScalarSample(values, gradients)

    def sample_with_hessian(self, positions):
        self.calls[2] += 1
        x, y, z = positions.T
        hessians = np.zeros((len(positions), 3, 3))
        if self.second_linear:
            values = 2.0 + x - 3.0 * y + z**2
            gradients = np.column_stack(
                (np.ones(len(x)), -3.0 * np.ones(len(x)), 2.0 * z)
            )
            hessians[:, 2, 2] = 2.0
        else:
            values = 1.0 + 2.0 * x - y + 3.0 * z**2
            gradients = np.column_stack(
                (2.0 * np.ones(len(x)), -np.ones(len(x)), 6.0 * z)
            )
            hessians[:, 2, 2] = 6.0
        return ScalarHessianSample(values, gradients, hessians)


class _SquareResponse:
    def sample(self, values):
        return values**2

    def derivative(self, values):
        return 2.0 * values

    def second_derivative(self, values):
        return np.full_like(values, 2.0)


def test_scalar_operators_compose_polynomial_values_and_cross_derivatives_lazily():
    positions = np.array([[0.2, -0.4, 0.5], [-0.3, 0.7, -0.2]])
    x, y, z = positions.T
    left = _PolynomialField(False)
    right = _PolynomialField(True)

    product = ProductScalarField(left, right)
    value = product.sample(positions)
    np.testing.assert_allclose(
        value, (1 + 2 * x - y + 3 * z**2) * (2 + x - 3 * y + z**2)
    )
    assert left.calls == [1, 0, 0]
    assert right.calls == [1, 0, 0]

    sample = product.sample_with_hessian(positions)
    f = 1 + 2 * x - y + 3 * z**2
    g = 2 + x - 3 * y + z**2
    grad_f = np.column_stack((np.full(len(x), 2.0), -np.ones(len(x)), 6 * z))
    grad_g = np.column_stack((np.ones(len(x)), -3 * np.ones(len(x)), 2 * z))
    hess_f = np.zeros((len(x), 3, 3))
    hess_g = np.zeros((len(x), 3, 3))
    hess_f[:, 2, 2] = 6.0
    hess_g[:, 2, 2] = 2.0
    expected_hessian = (
        hess_f * g[:, None, None]
        + hess_g * f[:, None, None]
        + grad_f[:, :, None] * grad_g[:, None, :]
        + grad_g[:, :, None] * grad_f[:, None, :]
    )
    np.testing.assert_allclose(sample.values, f * g)
    np.testing.assert_allclose(
        sample.gradients, grad_f * g[:, None] + grad_g * f[:, None]
    )
    np.testing.assert_allclose(sample.hessians, expected_hessian)
    assert not sample.hessians.flags.writeable
    assert left.calls == [1, 0, 1]
    assert right.calls == [1, 0, 1]

    square = ResponseScalarField(left, _SquareResponse())
    squared = square.sample_with_hessian(positions)
    np.testing.assert_allclose(squared.values, f**2)
    np.testing.assert_allclose(
        squared.hessians,
        2 * f[:, None, None] * hess_f + 2 * grad_f[:, :, None] * grad_f[:, None, :],
    )
    assert left.calls[2] == 2

    scaled = ScaleScalarField(left, -2.5).sample_with_gradient(positions)
    np.testing.assert_allclose(scaled.values, -2.5 * f)
    np.testing.assert_allclose(scaled.gradients, -2.5 * grad_f)
    constant = ConstantScalarField(3.0).sample_with_hessian(np.empty((0, 3)))
    assert constant.values.shape == (0,)
    assert constant.gradients.shape == (0, 3)
    assert constant.hessians.shape == (0, 3, 3)
    assert not constant.values.flags.writeable
