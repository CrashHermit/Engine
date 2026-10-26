import numpy as np
import pytest

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.rod import RodScalarField


def _modifier(points, axis_a, axis_b, scale):
    values = 1.0 + scale * points[:, axis_a] * points[:, axis_b]
    gradients = np.zeros_like(points)
    gradients[:, axis_a] += scale * points[:, axis_b]
    gradients[:, axis_b] += scale * points[:, axis_a]
    hessians = np.zeros((len(points), 3, 3))
    hessians[:, axis_a, axis_b] += scale
    hessians[:, axis_b, axis_a] += scale
    return ScalarHessianSample(values, gradients, hessians)


class PolynomialScalarField:
    def __init__(self, axis_a, axis_b, scale):
        self.axis_a = axis_a
        self.axis_b = axis_b
        self.scale = scale

    def sample(self, points):
        return _modifier(points, self.axis_a, self.axis_b, self.scale).values

    def sample_with_gradient(self, points):
        sample = _modifier(points, self.axis_a, self.axis_b, self.scale)
        return ScalarSample(sample.values, sample.gradients)

    def sample_with_hessian(self, points):
        return _modifier(points, self.axis_a, self.axis_b, self.scale)


@pytest.mark.parametrize("power", [0.0, 1.0, 2.0, 2.5, 3.0])
def test_modified_rod_hessians_match_actual_gradient_changes(power):
    field = RodScalarField(
        np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 0.5]]),
        np.array([0.8, 0.9]),
        np.array([1.8, 2.0]),
        np.array([0.7, -0.3]),
        profile_power=power,
        width_multiplier=PolynomialScalarField(0, 0, 0.1),
        length_multiplier=PolynomialScalarField(0, 1, 0.07),
        height_multiplier=PolynomialScalarField(1, 2, -0.05),
    )
    points = np.array(
        [
            [0.12, 0.08, 0.08],
            [0.1, 0.03, 1.69],
            [-0.2, 0.1, 0.6],
            [0.4, 0.3, 0.2],
            [-2.0, -1.0, -0.5],
        ]
    )
    sample = field.sample_with_hessian(points)
    first = field.sample_with_gradient(points)
    np.testing.assert_allclose(sample.values, first.values, atol=1e-13)
    np.testing.assert_allclose(sample.gradients, first.gradients, atol=1e-12)
    step = 1e-5
    numerical = np.stack(
        [
            (
                field.sample_with_gradient(points + step * axis).gradients
                - field.sample_with_gradient(points - step * axis).gradients
            )
            / (2 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(sample.hessians, numerical, rtol=3e-5, atol=3e-7)
    np.testing.assert_allclose(
        sample.hessians, sample.hessians.swapaxes(-1, -2), atol=1e-13
    )
    split = [
        field.sample_with_hessian(points[:2]),
        field.sample_with_hessian(points[2:]),
    ]
    np.testing.assert_array_equal(
        np.concatenate([s.hessians for s in split]), sample.hessians
    )
    for array in (sample.values, sample.gradients, sample.hessians):
        assert not array.flags.writeable


def test_cubic_rod_hessian_has_correct_peak_and_zero_support_joins():
    field = RodScalarField(
        np.array([[0.0, 0.0, 1.0]]), np.ones(1), np.full(1, 2.0), np.ones(1)
    )
    points = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [2.0, 0.0, 1.0],
        ]
    )
    sample = field.sample_with_hessian(points)
    np.testing.assert_array_equal(sample.hessians[0], np.diag([-6.0, -6.0, 0.0]))
    np.testing.assert_array_equal(sample.hessians[1:], 0.0)
    for join in (np.array([1.0, 0.0, 1.0]), np.zeros(3), np.array([0.0, 0.0, 2.0])):
        around = join + 1e-6 * np.vstack((np.eye(3), -np.eye(3)))
        assert np.max(np.abs(field.sample_with_hessian(around).hessians)) < 0.01
    empty = field.sample_with_hessian(np.empty((0, 3)))
    assert empty.hessians.shape == (0, 3, 3)
    no_rods = RodScalarField(np.empty((0, 3)), np.empty(0), np.empty(0), np.empty(0))
    np.testing.assert_array_equal(no_rods.sample_with_hessian(points).hessians, 0.0)
