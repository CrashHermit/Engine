import numpy as np
import pytest

from src.worldgen.climate.wetness import LatitudeWetnessField, WetnessConfig
from src.worldgen.field.axis import AxialCoordinateField


def _points_at_latitudes(degrees):
    latitudes = np.deg2rad(degrees)
    return np.column_stack(
        (np.cos(latitudes), np.zeros(len(latitudes)), np.sin(latitudes))
    )


def _config():
    return WetnessConfig(
        equator_wetness=0.91,
        subtropical_wetness=0.22,
        midlatitude_wetness=0.68,
        pole_wetness=0.13,
        subtropical_latitude_degrees=27.0,
        midlatitude_latitude_degrees=63.0,
    )


def test_wetness_honors_configured_control_latitudes_and_wet_dry_ordering():
    config = _config()
    field = LatitudeWetnessField(
        AxialCoordinateField(np.array([0.0, 0.0, 1.0])), config
    )
    degrees = np.array([0.0, 27.0, 45.0, 63.0, 90.0])
    values = field.sample(_points_at_latitudes(degrees))
    np.testing.assert_allclose(
        values[[0, 1, 3, 4]],
        [
            config.equator_wetness,
            config.subtropical_wetness,
            config.midlatitude_wetness,
            config.pole_wetness,
        ],
        atol=1e-14,
        rtol=0.0,
    )
    assert config.subtropical_wetness < values[2] < config.midlatitude_wetness
    assert values[0] > values[1] < values[3] > values[4]
    assert not values.flags.writeable


def test_wetness_is_hemispherically_symmetric_and_bounded_off_sphere():
    config = _config()
    field = LatitudeWetnessField(
        AxialCoordinateField(np.array([0.0, 0.0, 1.0])), config
    )
    points = np.array(
        [[0.4, -0.7, 0.0], [2.0, 1.0, 0.3], [-0.2, 0.5, 1.4], [0.0, 0.0, 0.0]]
    )
    values = field.sample(points)
    reflected = field.sample(points * np.array([1.0, 1.0, -1.0]))

    np.testing.assert_array_equal(values, reflected)
    assert np.all(values >= config.pole_wetness)
    assert np.all(values <= config.equator_wetness)
    np.testing.assert_array_equal(values[-1], config.equator_wetness)


def test_wetness_has_c2_equator_and_profile_joins():
    config = _config()
    field = LatitudeWetnessField(
        AxialCoordinateField(np.array([0.0, 0.0, 1.0])), config
    )
    interior = np.sin(
        np.deg2rad(
            [config.subtropical_latitude_degrees, config.midlatitude_latitude_degrees]
        )
    )
    joins = np.array([-1.0, -interior[1], -interior[0], 0.0, *interior, 1.0])
    centers = np.column_stack((np.zeros(len(joins)), np.zeros(len(joins)), joins))
    np.testing.assert_allclose(
        field.sample_with_gradient(centers).gradients, 0.0, atol=1e-13
    )
    # At a C2 extremum, the gradient approaches zero quadratically.
    previous_error = None
    for epsilon in (1e-4, 1e-5, 1e-6):
        around = np.vstack(
            (centers - [0.0, 0.0, epsilon], centers + [0.0, 0.0, epsilon])
        )
        error = np.max(np.abs(field.sample_with_gradient(around).gradients))
        if previous_error is not None:
            assert error < 0.02 * previous_error
        previous_error = error


def test_tilted_axis_wetness_gradient_matches_finite_differences_and_constant_is_flat():
    axis = AxialCoordinateField(np.array([1.0, 2.0, -2.0]))
    field = LatitudeWetnessField(axis, _config())
    points = np.array(
        [[0.2, -0.3, 0.4], [1.2, 0.3, -0.1], [-0.5, 0.7, -1.3], [0.0, 0.0, 0.0]]
    )
    sample = field.sample_with_gradient(points)
    step = 1e-6
    numerical = np.column_stack(
        [
            (
                field.sample(points + np.eye(3)[i] * step)
                - field.sample(points - np.eye(3)[i] * step)
            )
            / (2.0 * step)
            for i in range(3)
        ]
    )
    np.testing.assert_allclose(sample.gradients, numerical, rtol=2e-6, atol=2e-8)
    np.testing.assert_array_equal(sample.values, field.sample(points))

    constant = LatitudeWetnessField(
        axis,
        WetnessConfig(
            equator_wetness=0.37,
            subtropical_wetness=0.37,
            midlatitude_wetness=0.37,
            pole_wetness=0.37,
            subtropical_latitude_degrees=27.0,
            midlatitude_latitude_degrees=63.0,
        ),
    ).sample_with_gradient(points)
    np.testing.assert_array_equal(constant.values, np.full(len(points), 0.37))
    np.testing.assert_array_equal(constant.gradients, np.zeros_like(points))
    assert not sample.values.flags.writeable
    assert not sample.gradients.flags.writeable


@pytest.mark.parametrize("axis_direction", [(0.0, 0.0, 1.0), (1.0, 2.0, -2.0)])
def test_wetness_is_independent_of_batch_layout_and_axis_scale(axis_direction):
    config = _config()
    axis = AxialCoordinateField(np.array(axis_direction))
    field = LatitudeWetnessField(axis, config)
    points = np.random.default_rng(31).uniform(-1.5, 1.5, (17, 3))
    original = points.copy()
    points.setflags(write=False)
    whole = field.sample_with_gradient(points)
    for indices in (
        slice(None, None, 2),
        slice(0, 7),
        slice(7, None),
        np.arange(16, -1, -1),
    ):
        sample = field.sample_with_gradient(points[indices])
        np.testing.assert_array_equal(sample.values, whole.values[indices])
        np.testing.assert_array_equal(sample.gradients, whole.gradients[indices])
    reversed_axis = LatitudeWetnessField(
        AxialCoordinateField(-2.0 * np.array(axis_direction)), config
    )
    np.testing.assert_array_equal(reversed_axis.sample(points), whole.values)
    np.testing.assert_array_equal(points, original)
    empty = field.sample_with_gradient(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert empty.values.dtype == empty.gradients.dtype == np.float64
    assert not empty.values.flags.writeable
    assert not empty.gradients.flags.writeable
