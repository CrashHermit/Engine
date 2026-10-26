from dataclasses import replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world
from src.worldgen_viewer.layers import elevation_colormap, layer_style
from src.worldgen.geometry.height import radial_surface_slope
from src.worldgen.world import WorldSample


def _sample(world):
    return WorldSample(geology=world.geology, climate=world.climate)


def test_public_layers_and_meter_elevation_styles():
    world = generate_world(WorldgenConfig(seed=17, subdivision_frequency=2))
    sample = _sample(world)

    default = layer_style(sample, "elevation", radius_m=world.radius_m)
    coastal = layer_style(sample, "coastal-elevation", radius_m=world.radius_m)
    elevation_m = sample.geology.elevation * world.radius_m
    coastal_m = sample.geology.coastal_elevation * world.radius_m
    for style, values in ((default, elevation_m), (coastal, coastal_m)):
        assert style.values.dtype == np.float64
        assert np.isfinite(style.values).all()
        assert style.clim[0] <= min(0.0, values.min())
        assert style.clim[1] >= max(0.0, values.max())
    fixed = layer_style(
        sample,
        "elevation",
        radius_m=world.radius_m,
        elevation_range=(-12_000.0, 8_000.0),
    )
    assert fixed.clim == (-12_000.0, 8_000.0)
    fixed_map = elevation_colormap(fixed.clim)
    np.testing.assert_allclose(
        fixed_map(0.6)[:3], np.array([244, 241, 220]) / 255, atol=0.01
    )


def test_elevation_colormap_has_bathymetry_and_hypsometric_steps():
    cmap = elevation_colormap((-12_000.0, 8_000.0))
    deep_ocean = np.asarray(cmap(0.1)[:3])
    shallow_ocean = np.asarray(cmap(0.45)[:3])
    lowland = np.asarray(cmap(0.66)[:3])
    highland = np.asarray(cmap(0.88)[:3])
    summit = np.asarray(cmap(0.99)[:3])
    assert deep_ocean[2] > deep_ocean[0]
    assert shallow_ocean[1] > shallow_ocean[0]
    assert lowland[1] > lowland[0]
    assert highland[0] > highland[2]
    assert np.all(summit > 0.8)
    assert cmap.N >= 256


def test_one_sided_elevation_colormaps_crop_to_land_and_ocean_ranges():
    land = elevation_colormap((100.0, 1_000.0))
    full_land = elevation_colormap((0.0, 1_000.0))
    ocean = elevation_colormap((-1_000.0, -100.0))
    full_ocean = elevation_colormap((-1_000.0, 0.0))

    np.testing.assert_allclose(land(0.0), full_land(0.1), atol=1e-3)
    np.testing.assert_allclose(land(1.0), full_land(1.0), atol=1e-3)
    np.testing.assert_allclose(ocean(0.0), full_ocean(0.0), atol=1e-3)
    np.testing.assert_allclose(ocean(1.0), full_ocean(0.9), atol=1e-3)
    assert np.isfinite(land(np.linspace(0.0, 1.0, 257))).all()
    assert np.isfinite(ocean(np.linspace(0.0, 1.0, 257))).all()


def test_variation_and_tectonic_styles_are_signed_meter_channels():
    config = WorldgenConfig(seed=17, subdivision_frequency=2)
    config = replace(
        config,
        geology=replace(
            config.geology,
            variation=replace(config.geology.variation, amplitude_percent=0.01),
        ),
    )
    world = generate_world(config)
    sample = _sample(world)
    for layer, fraction_name in (
        ("terrain-variation", "terrain_variation"),
        ("tectonic-relief", "tectonic_relief"),
        ("convergent-relief", "convergent_relief"),
        ("divergent-relief", "divergent_relief"),
        ("transform-relief", "transform_relief"),
        ("shear-relief", "shear_relief"),
        ("volcanic-relief", "volcanic_relief"),
    ):
        style = layer_style(sample, layer, radius_m=world.radius_m)
        np.testing.assert_array_equal(
            style.values, getattr(sample.geology, fraction_name) * world.radius_m
        )
        assert style.cmap == "coolwarm"
        assert style.clim[0] < 0.0 < style.clim[1]


def test_categorical_styles_use_named_sampled_region_ids():
    world = generate_world(WorldgenConfig(seed=17, subdivision_frequency=2))
    sample = _sample(world)
    for layer in ("plates", "crust", "crust-regions"):
        style = layer_style(sample, layer, radius_m=world.radius_m)
        assert style.categorical
        assert len(style.values) == len(world.mesh.vertices)
    np.testing.assert_array_equal(
        layer_style(sample, "crust-regions", radius_m=world.radius_m).values,
        world.geology.crust_region_ids,
    )
    for layer in ("continental-weight", "max-plate-weight"):
        assert layer_style(sample, layer, radius_m=world.radius_m).clim == (0.0, 1.0)


def test_slope_style_uses_analytic_meter_gradient():
    world = generate_world(WorldgenConfig(seed=17, subdivision_frequency=2))
    directions = world.mesh.vertices
    radius = world.radius_m
    sample = _sample(world)
    differential = world.field.sample_elevation_meters_with_gradient(
        directions, radius_m=radius
    )
    expected = radial_surface_slope(directions, differential, radius_m=radius)
    style = layer_style(
        sample,
        "slope",
        radius_m=radius,
        sample_directions=directions,
        elevation_gradient=differential,
    )
    assert style.title == "Surface slope (degrees)"
    assert style.cmap == "magma"
    assert style.clim == (0.0, 90.0)
    np.testing.assert_array_equal(style.values, expected)
    assert not style.values.flags.writeable
