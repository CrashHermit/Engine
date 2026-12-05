import numpy as np

from src.worldgen.climate.ascent import AscentField
from src.worldgen.field.axis import AxialCoordinateField, RadialAxialCoordinateField


def _field(axis=(0.0, 0.0, 1.0)):
    return AscentField(
        RadialAxialCoordinateField(
            AxialCoordinateField(np.asarray(axis, dtype=np.float64))
        )
    )


def _points_at_latitudes(degrees, axis=(0.0, 0.0, 1.0)):
    radians = np.deg2rad(degrees)
    local = np.column_stack((np.cos(radians), np.zeros(len(radians)), np.sin(radians)))
    direction = np.asarray(axis, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    reference = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(reference, direction)) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    east = np.cross(direction, reference)
    east /= np.linalg.norm(east)
    north = np.cross(direction, east)
    return (
        local[:, :1] * east
        + local[:, 1:2] * np.cross(direction, east)
        + local[:, 2:] * direction
    )


def test_ascent_has_fourier_latitude_profile_and_zero_crossings():
    field = _field()
    degrees = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])
    mu = np.sin(np.deg2rad(degrees))
    np.testing.assert_allclose(
        field.sample_from_latitude(mu), [1, 0, -1, 0, 1, 0, -1], atol=2e-14
    )
    values = field.sample(_points_at_latitudes(degrees))
    np.testing.assert_allclose(values, [1, 0, -1, 0, 1, 0, -1], atol=2e-14)
    assert not values.flags.writeable


def test_ascent_is_hemispherically_symmetric_radial_and_axis_covariant():
    axis = np.array([1.0, 2.0, -2.0])
    degrees = np.array([-82.0, -45.0, -13.0, 0.0, 28.0, 67.0, 90.0])
    points = _points_at_latitudes(degrees, axis)
    field = _field(axis)
    baseline = field.sample(points)
    np.testing.assert_allclose(
        baseline,
        field.sample(points * np.array([0.3, 4.0, 2.1, 7.0, 1.2, 9.0, 3.0])[:, None]),
        atol=2e-14,
    )
    np.testing.assert_allclose(
        baseline, field.sample(_points_at_latitudes(-degrees, axis)), atol=2e-14
    )
    rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    rotated = _field(rotation @ axis).sample(points @ rotation.T)
    np.testing.assert_allclose(rotated, baseline, atol=2e-14)


def test_ascent_analytic_gradient_and_hessian_match_finite_differences():
    field = _field((1.0, 2.0, -2.0))
    points = np.array([[0.7, -1.1, 2.3], [2.0, 0.4, -0.6], [-1.3, 1.7, 0.2]])
    axis = np.array([1.0, 2.0, -2.0])
    axis /= np.linalg.norm(axis)
    points = np.vstack(
        (points, axis, -axis, _points_at_latitudes([0.0], (1.0, 2.0, -2.0)))
    )
    analytic = field.sample_with_hessian(points)
    step = 1e-5
    numeric_gradient = np.empty_like(analytic.gradients)
    numeric_hessian = np.empty_like(analytic.hessians)
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        plus = field.sample(points + delta)
        minus = field.sample(points - delta)
        numeric_gradient[:, axis] = (plus - minus) / (2 * step)
        numeric_hessian[:, :, axis] = (
            field.sample_with_gradient(points + delta).gradients
            - field.sample_with_gradient(points - delta).gradients
        ) / (2 * step)
    np.testing.assert_allclose(
        analytic.gradients, numeric_gradient, rtol=2e-7, atol=2e-8
    )
    np.testing.assert_allclose(analytic.hessians, numeric_hessian, rtol=2e-6, atol=2e-7)
    scaled_sample = field.sample_with_hessian(points * 3.7)
    np.testing.assert_allclose(scaled_sample.values, analytic.values, atol=2e-14)
    np.testing.assert_allclose(
        scaled_sample.gradients, analytic.gradients / 3.7, rtol=2e-14, atol=2e-14
    )
    np.testing.assert_allclose(
        scaled_sample.hessians,
        analytic.hessians / (3.7**2),
        rtol=2e-13,
        atol=2e-14,
    )


def test_ascent_supports_readonly_strided_and_empty_batches():
    field = _field((1.0, 2.0, -2.0))
    source = np.random.default_rng(19).normal(size=(30, 3))
    points = source[::3]
    points.setflags(write=False)
    sampled = field.sample_with_hessian(points)
    assert sampled.values.shape == (10,)
    assert sampled.gradients.shape == (10, 3)
    assert sampled.hessians.shape == (10, 3, 3)
    for values in (sampled.values, sampled.gradients, sampled.hessians):
        assert values.dtype == np.float64
        assert not values.flags.writeable
    empty = field.sample_with_hessian(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert empty.hessians.shape == (0, 3, 3)
