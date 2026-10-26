import numpy as np

from src.worldgen.field.differential import ScalarSample
from src.worldgen.geometry.height import radial_surface_normals, radial_surface_slope


RADIUS_M = 6_371_000.0


def test_radial_slope_and_normals_use_physical_gradient():
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    elevation = ScalarSample(
        np.array([500.0, 500.0]),
        np.array([[0.0, 0.0, 12_000.0], [0.0, 0.0, -12_000.0]]),
    )

    expected_slope = np.degrees(np.arctan2(12_000.0, RADIUS_M + 500.0))
    np.testing.assert_allclose(
        radial_surface_slope(directions, elevation, radius_m=RADIUS_M),
        expected_slope,
        atol=1e-12,
    )
    expected_normals = np.array(
        [[RADIUS_M + 500.0, 0.0, -12_000.0], [0.0, RADIUS_M + 500.0, 12_000.0]]
    )
    expected_normals /= np.linalg.norm(expected_normals, axis=1, keepdims=True)
    np.testing.assert_allclose(
        radial_surface_normals(directions, elevation, radius_m=RADIUS_M),
        expected_normals,
    )


def test_radius_scaling_preserves_slope_and_scales_gradient_influence():
    directions = np.array([[1.0, 0.0, 0.0]])
    elevation = ScalarSample(np.array([500.0]), np.array([[0.0, 0.0, 12_000.0]]))
    slope = radial_surface_slope(directions, elevation, radius_m=RADIUS_M)
    doubled = ScalarSample(elevation.values * 2.0, elevation.gradients * 2.0)
    doubled_slope = radial_surface_slope(directions, doubled, radius_m=2.0 * RADIUS_M)
    np.testing.assert_allclose(doubled_slope, slope, rtol=1e-12, atol=1e-12)


def test_empty_queries_return_readonly_arrays():
    directions = np.empty((0, 3), dtype=np.float64)
    elevation = ScalarSample(np.empty(0), np.empty((0, 3)))
    for result in (
        radial_surface_slope(directions, elevation, radius_m=RADIUS_M),
        radial_surface_normals(directions, elevation, radius_m=RADIUS_M),
    ):
        assert result.shape[0] == 0
        assert not result.flags.writeable


def test_arbitrary_requested_unit_directions_are_used_directly():
    directions = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, -1.0]])
    elevation = ScalarSample(
        np.zeros(2),
        np.array([[0.0, 0.0, 2_000.0], [10_000.0, -3_000.0, 0.0]]),
    )
    slopes = radial_surface_slope(directions, elevation, radius_m=RADIUS_M)
    normals = radial_surface_normals(directions, elevation, radius_m=RADIUS_M)
    assert slopes.shape == (2,)
    assert normals.shape == (2, 3)
    assert not slopes.flags.writeable
    assert not normals.flags.writeable
    assert np.isfinite(slopes).all()
    assert np.isfinite(normals).all()


def test_radial_elevation_gradient_does_not_create_slope_or_change_normals():
    directions = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, -1.0]])
    elevation = ScalarSample(np.zeros(3), 20_000.0 * directions)
    np.testing.assert_allclose(
        radial_surface_slope(directions, elevation, radius_m=RADIUS_M), 0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        radial_surface_normals(directions, elevation, radius_m=RADIUS_M), directions
    )
