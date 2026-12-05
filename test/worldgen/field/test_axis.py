import numpy as np

from src.worldgen.field.axis import AxialCoordinateField, RadialAxialCoordinateField


def test_axial_coordinate_is_linear_off_sphere_with_constant_gradient() -> None:
    field = AxialCoordinateField(np.array([0.0, 0.0, 4.0]))
    positions = np.array(
        [
            [0.0, 0.0, 2.5],
            [0.0, 0.0, -3.0],
            [2.0, -1.0, 0.0],
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ]
    )

    sample = field.sample_with_gradient(positions)

    np.testing.assert_array_equal(sample.values, [2.5, -3.0, 0.0, 3.0, 0.0])
    np.testing.assert_array_equal(
        sample.gradients, np.broadcast_to([0.0, 0.0, 1.0], (5, 3))
    )
    np.testing.assert_array_equal(field.sample(positions), sample.values)
    assert not field.direction.flags.writeable
    assert not sample.values.flags.writeable
    assert not sample.gradients.flags.writeable


def test_tilted_reversed_axis_strided_and_empty_positions() -> None:
    source_direction = np.array([2.0, -2.0, 1.0])
    field = AxialCoordinateField(source_direction)
    source_direction[:] = 99.0
    axis = np.array([2.0, -2.0, 1.0]) / 3.0
    stored_direction = field.direction.copy()
    points = np.arange(30.0).reshape(10, 3)[::2]

    values = field.sample(points)
    reversed_field = AxialCoordinateField(-stored_direction)
    reversed_values = reversed_field.sample(points)
    empty = field.sample_with_gradient(np.empty((0, 3)))

    np.testing.assert_allclose(values, points @ axis)
    np.testing.assert_allclose(reversed_values, -values)
    np.testing.assert_array_equal(field.direction, axis)
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert not empty.values.flags.writeable
    assert not empty.gradients.flags.writeable


def test_radial_axial_coordinate_is_radius_invariant_with_scaled_derivatives():
    field = RadialAxialCoordinateField(AxialCoordinateField(np.array([1.0, 2.0, 2.0])))
    points = np.array([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.2, -0.4, 0.7]])
    sample = field.sample_with_hessian(points)
    scaled = field.sample_with_hessian(3.0 * points)

    np.testing.assert_allclose(sample.values[:2], [2.0 / 3.0, 1.0 / 3.0])
    np.testing.assert_allclose(scaled.values, sample.values)
    np.testing.assert_allclose(scaled.gradients, sample.gradients / 3.0)
    np.testing.assert_allclose(scaled.hessians, sample.hessians / 9.0)
    np.testing.assert_allclose(
        np.einsum("ij,ij->i", sample.gradients, points), 0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        np.einsum("ijk,ik->ij", sample.hessians, points), -sample.gradients, atol=1e-15
    )
    np.testing.assert_array_equal(field.sample(points), sample.values)


def test_radial_axial_coordinate_has_analytic_cartesian_derivatives():
    field = RadialAxialCoordinateField(AxialCoordinateField(np.array([2.0, -1.0, 3.0])))
    backing = np.random.default_rng(78).uniform(0.2, 2.0, (14, 3))
    points = backing[::2]
    original = points.copy()
    points.setflags(write=False)
    sample = field.sample_with_hessian(points)
    step = 1e-5
    gradient = np.empty_like(sample.gradients)
    hessian = np.empty_like(sample.hessians)
    for axis in range(3):
        offset = np.eye(3)[axis] * step
        gradient[:, axis] = (
            field.sample(points + offset) - field.sample(points - offset)
        ) / (2.0 * step)
        hessian[:, :, axis] = (
            field.sample_with_gradient(points + offset).gradients
            - field.sample_with_gradient(points - offset).gradients
        ) / (2.0 * step)
    np.testing.assert_allclose(sample.gradients, gradient, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(sample.hessians, hessian, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(points, original)
    for values in (sample.values, sample.gradients, sample.hessians):
        assert not values.flags.writeable
    empty = field.sample_with_hessian(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert empty.hessians.shape == (0, 3, 3)
