import numpy as np

from src.worldgen.climate.config import ClimateConfig
from src.worldgen.climate.generate import generate_climate_field
from src.worldgen.climate.solar_exposure import SolarExposureField
from src.worldgen.field.axis import AxialCoordinateField, RadialAxialCoordinateField


def _field(axis=(0.0, 0.0, 1.0), orbital_normal=(0.0, 0.0, 1.0)):
    return SolarExposureField(
        RadialAxialCoordinateField(
            AxialCoordinateField(np.asarray(axis, dtype=np.float64))
        ),
        orbital_normal,
    )


def test_aligned_and_perpendicular_orbit_profiles_have_known_values():
    points = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    aligned = _field().sample(points)
    np.testing.assert_allclose(aligned, [1.3125, 0.375, 0.375], atol=1e-15)
    perpendicular = _field(orbital_normal=(1.0, 0.0, 0.0)).sample(points)
    np.testing.assert_allclose(perpendicular, [0.84375, 1.3125, 1.3125], atol=1e-15)


def test_earthlike_tilt_has_expected_symmetric_latitude_shape():
    tilt_axis = (0.0, 0.3977885074, 0.9174771405)
    field = _field(axis=tilt_axis)
    points = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    values = field.sample(points)
    np.testing.assert_allclose(values[1], values[2], atol=1e-15)
    assert values[0] > values[1]
    assert np.all(np.isfinite(values))
    assert np.ptp(values) > 0.1


def test_exposure_is_invariant_to_common_rotation_axis_scaling_and_sign():
    points = np.random.default_rng(51).normal(size=(73, 3))
    points += np.array([0.2, -0.3, 0.4])
    axis = np.array([1.0, 2.0, -2.0])
    normal = np.array([-0.3, 0.4, 0.7])
    baseline = _field(axis, normal).sample(points)
    np.testing.assert_allclose(_field(3.7 * axis, normal).sample(points), baseline)
    np.testing.assert_allclose(_field(-axis, normal).sample(points), baseline)
    np.testing.assert_allclose(_field(axis, -normal).sample(points), baseline)
    rotation, _ = np.linalg.qr(np.random.default_rng(19).normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    rotated = _field(rotation @ axis, rotation @ normal).sample(points @ rotation.T)
    np.testing.assert_allclose(rotated, baseline, rtol=1e-14, atol=1e-14)


def test_exposure_is_radially_invariant_and_sphere_mean_is_one():
    field = _field((1.0, 2.0, -2.0), (0.3, -0.6, 0.8))
    points = np.random.default_rng(44).normal(size=(59, 3))
    np.testing.assert_allclose(field.sample(points), field.sample(points * 8.25))
    # Uniform-sphere averaging reduces to uniform integration over spin-axis mu.
    mu, weights = np.polynomial.legendre.leggauss(64)
    axis = np.array([1.0, 2.0, -2.0])
    axis /= np.linalg.norm(axis)
    first = np.cross(axis, [0.0, 0.0, 1.0])
    first /= np.linalg.norm(first)
    latitude_points = mu[:, None] * axis + np.sqrt(1.0 - mu * mu)[:, None] * first
    mean = np.dot(weights, field.sample(latitude_points)) / 2.0
    np.testing.assert_allclose(mean, 1.0, atol=2e-15)


def test_off_unit_analytic_derivatives_match_finite_differences():
    field = _field((1.0, 2.0, -2.0), (0.2, -0.5, 0.7))
    points = np.random.default_rng(531).uniform(-1.5, 1.5, (34, 3)) + [0.15, 0.2, -0.1]
    points[0] = [0.2, -0.3, 0.4]
    points = points[::2]
    analytic = field.sample_with_hessian(points)
    step = 1e-5
    gradient = np.column_stack(
        [
            (field.sample(points + step * axis) - field.sample(points - step * axis))
            / (2 * step)
            for axis in np.eye(3)
        ]
    )
    hessian = np.stack(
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
    np.testing.assert_allclose(analytic.gradients, gradient, rtol=2e-7, atol=2e-8)
    np.testing.assert_allclose(analytic.hessians, hessian, rtol=2e-6, atol=2e-7)


def test_queries_support_readonly_strided_and_empty_batches():
    field = _field((1.0, 2.0, -2.0), (0.2, -0.5, 0.7))
    backing = np.random.default_rng(531).uniform(-1.5, 1.5, (34, 3))
    points = backing[::2]
    points.setflags(write=False)
    original = backing.copy()
    analytic = field.sample_with_hessian(points)
    selected = field.sample_with_hessian(points[[7, 0, 3, 3]])
    empty = field.sample_with_hessian(np.empty((0, 3)))
    for name, shape in (
        ("values", (0,)),
        ("gradients", (0, 3)),
        ("hessians", (0, 3, 3)),
    ):
        np.testing.assert_array_equal(
            getattr(selected, name), getattr(analytic, name)[[7, 0, 3, 3]]
        )
        assert getattr(analytic, name).dtype == np.float64
        assert not getattr(analytic, name).flags.writeable
        assert getattr(empty, name).shape == shape
        assert not getattr(empty, name).flags.writeable
    np.testing.assert_array_equal(backing, original)


def test_orbital_normal_changes_exposure_but_not_circulation_or_precipitation():
    config = ClimateConfig()
    axis = (1.0, 2.0, 2.0)
    climate = generate_climate_field(config, axis, (0.0, 0.0, 1.0))
    altered = generate_climate_field(config, axis, (1.0, 0.0, 0.0))
    points = np.random.default_rng(73).uniform(-1.2, 1.2, (1307, 3))
    base = climate.sample(points)
    changed = altered.sample(points)
    assert np.any(base.solar_exposure != changed.solar_exposure)
    np.testing.assert_array_equal(
        base.circulation.wind_vectors_m_s, changed.circulation.wind_vectors_m_s
    )
    np.testing.assert_array_equal(
        base.precipitation_tendency, changed.precipitation_tendency
    )
    assert not base.solar_exposure.flags.writeable
    assert climate.sample(np.empty((0, 3))).solar_exposure.shape == (0,)
