from dataclasses import replace

import numpy as np

from src.worldgen.climate.ascent import AscentField
from src.worldgen.climate.config import ClimateConfig
from src.worldgen.climate.generate import (
    generate_climate_field,
    generate_circulation_field,
)
from src.worldgen.climate.precipitation import PrecipitationConfig, PrecipitationField
from src.worldgen.field.axis import AxialCoordinateField, RadialAxialCoordinateField
from src.worldgen.field.volume import SphericalVolumeConfig, SphericalVolumeField


def _ascent(axis=(0.0, 0.0, 1.0)):
    return AscentField(
        RadialAxialCoordinateField(
            AxialCoordinateField(np.asarray(axis, dtype=np.float64))
        )
    )


def _points_at_latitudes(degrees):
    radians = np.deg2rad(degrees)
    return np.column_stack((np.cos(radians), np.zeros(len(radians)), np.sin(radians)))


def test_precipitation_maps_wet_dry_and_neutral_ascent_without_clipping():
    ascent = _ascent()
    config = PrecipitationConfig()
    field = PrecipitationField(ascent, config)
    values = field.sample(_points_at_latitudes([0.0, 30.0, 45.0]))
    np.testing.assert_allclose(values, [0.9, 0.1, 0.5], atol=2e-14)
    np.testing.assert_allclose(
        field.sample_from_ascent(np.array([-1.0, 0.0, 1.0])), [0.1, 0.5, 0.9]
    )
    empty = field.sample_from_ascent(np.empty(0, dtype=np.float64))
    assert empty.shape == (0,)
    assert empty.dtype == np.float64
    assert not empty.flags.writeable


def test_precipitation_settings_and_zero_contrast_derivatives():
    ascent = _ascent((1.0, 2.0, -2.0))
    settings = PrecipitationField(
        ascent, PrecipitationConfig(background=0.3, contrast=0.2)
    )
    np.testing.assert_allclose(
        settings.sample_from_ascent(np.array([-1.0, 0.0, 1.0])), [0.1, 0.3, 0.5]
    )
    constant = PrecipitationField(
        ascent, PrecipitationConfig(background=0.42, contrast=0.0)
    )
    points = np.array([[1.3, -0.2, 0.7], [-0.8, 2.1, 1.4]])
    sample = constant.sample_with_hessian(points)
    np.testing.assert_array_equal(sample.values, [0.42, 0.42])
    np.testing.assert_array_equal(sample.gradients, np.zeros((2, 3)))
    np.testing.assert_array_equal(sample.hessians, np.zeros((2, 3, 3)))


def test_precipitation_composes_analytic_generic_scalar_input():
    ascent = SphericalVolumeField(
        SphericalVolumeConfig(radius=1.0, transition_width=0.8)
    )
    field = PrecipitationField(
        ascent, PrecipitationConfig(background=0.4, contrast=0.3)
    )
    points = np.array([[1.1, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.3]])
    analytic = field.sample_with_hessian(points)
    step = 1e-5
    gradient = np.empty_like(analytic.gradients)
    hessian = np.empty_like(analytic.hessians)
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = step
        gradient[:, axis] = (
            field.sample(points + delta) - field.sample(points - delta)
        ) / (2 * step)
        hessian[:, :, axis] = (
            field.sample_with_gradient(points + delta).gradients
            - field.sample_with_gradient(points - delta).gradients
        ) / (2 * step)
    np.testing.assert_allclose(analytic.gradients, gradient, rtol=2e-7, atol=2e-8)
    np.testing.assert_allclose(analytic.hessians, hessian, rtol=2e-6, atol=2e-7)


def test_wind_speed_does_not_control_precipitation_and_config_preserves_ascent_solar():
    config = ClimateConfig()
    faster = replace(
        config, circulation=replace(config.circulation, base_speed_m_s=20.0)
    )
    base_field = generate_climate_field(config, (1.0, 2.0, 2.0), (0.0, 0.0, 1.0))
    fast_field = generate_climate_field(faster, (1.0, 2.0, 2.0), (0.0, 0.0, 1.0))
    points = np.random.default_rng(73).uniform(-1.2, 1.2, (130, 3))
    base = base_field.sample(points)
    fast = fast_field.sample(points)
    np.testing.assert_array_equal(
        base.precipitation_tendency, fast.precipitation_tendency
    )
    assert np.any(
        base.circulation.wind_vectors_m_s != fast.circulation.wind_vectors_m_s
    )
    np.testing.assert_array_equal(
        base.circulation.ascent_tendency, fast.circulation.ascent_tendency
    )
    altered_orbit = generate_climate_field(
        config, (1.0, 2.0, 2.0), (1.0, 0.0, 0.0)
    ).sample(points)
    np.testing.assert_array_equal(
        base.precipitation_tendency, altered_orbit.precipitation_tendency
    )
    np.testing.assert_array_equal(
        base.circulation.wind_vectors_m_s, altered_orbit.circulation.wind_vectors_m_s
    )
    assert np.any(base.solar_exposure != altered_orbit.solar_exposure)
    changed_precip = replace(
        config, precipitation=PrecipitationConfig(background=0.55, contrast=0.25)
    )
    changed = generate_climate_field(
        changed_precip, (1.0, 2.0, 2.0), (0.0, 0.0, 1.0)
    ).sample(points)
    np.testing.assert_array_equal(
        base.circulation.wind_vectors_m_s, changed.circulation.wind_vectors_m_s
    )
    np.testing.assert_array_equal(
        base.circulation.ascent_tendency, changed.circulation.ascent_tendency
    )
    np.testing.assert_array_equal(base.solar_exposure, changed.solar_exposure)
    assert np.any(base.precipitation_tendency != changed.precipitation_tendency)


def test_grouped_climate_ascent_and_precipitation_are_immutable_and_order_stable():
    field = generate_circulation_field(ClimateConfig().circulation, (1.0, 2.0, 2.0))
    points = np.random.default_rng(8).normal(size=(41, 3))
    grouped = field.sample(points)
    independent = field.ascent.sample(points)
    np.testing.assert_array_equal(grouped.ascent_tendency, independent)
    assert not grouped.ascent_tendency.flags.writeable
    climate = generate_climate_field(ClimateConfig(), (1.0, 2.0, 2.0), (0.0, 0.0, 1.0))
    all_sample = climate.sample(points)
    order = np.random.default_rng(9).permutation(len(points))
    reordered = climate.sample(points[order])
    for attr in ("precipitation_tendency", "solar_exposure"):
        values = getattr(all_sample, attr)
        np.testing.assert_array_equal(values[order], getattr(reordered, attr))
        assert not values.flags.writeable
    np.testing.assert_array_equal(
        all_sample.precipitation_tendency,
        climate.precipitation.sample_from_ascent(
            all_sample.circulation.ascent_tendency
        ),
    )
    split = np.concatenate(
        (
            climate.sample(points[:17]).precipitation_tendency,
            climate.sample(points[17:]).precipitation_tendency,
        )
    )
    np.testing.assert_array_equal(split, all_sample.precipitation_tendency)
    empty = climate.sample(np.empty((0, 3)))
    assert empty.precipitation_tendency.shape == (0,)
    assert not empty.precipitation_tendency.flags.writeable
