from dataclasses import replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.geometry.differential import pushforward_normals


def _positions() -> np.ndarray:
    random = np.random.default_rng(90210)
    return np.vstack(
        (
            np.array([[0.0, 0.0, 0.25], [1.7, -0.2, 0.3], [-0.4, 0.8, 1.2]]),
            random.uniform(-1.5, 1.5, size=(257, 3)),
        )
    )


def _assert_arrays_equal(left, right) -> None:
    for name in left.__dataclass_fields__:
        first = getattr(left, name)
        second = getattr(right, name)
        if isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        else:
            _assert_arrays_equal(first, second)


def test_world_sampling_delegates_to_geology_and_keeps_variation_in_world_space():
    field = generate_world_field(WorldgenConfig(seed=2026))
    positions = _positions()
    untouched = positions.copy()

    sample = field.sample_world(positions)
    grouped = field.geology.sample(positions)
    _assert_arrays_equal(sample.geology, grouped)
    assert not hasattr(sample, "elevation")
    assert not hasattr(field, "elevation")
    source = field.geology.warp.sample(positions)
    variation = field.geology.terrain_variation.sample(positions)
    np.testing.assert_array_equal(
        field.geology.elevation.sample(positions), grouped.elevation
    )
    np.testing.assert_array_equal(positions, untouched)
    assert np.any(
        np.abs(variation - field.geology.terrain_variation.sample(source)) > 1e-10
    )
    assert not grouped.elevation.flags.writeable


def test_zero_variation_preserves_every_other_geology_channel():
    config = WorldgenConfig(seed=123)
    enabled = generate_world_field(config)
    disabled = generate_world_field(
        replace(
            config,
            geology=replace(
                config.geology,
                variation=replace(config.geology.variation, amplitude_percent=0.0),
            ),
        )
    )
    positions = _positions()
    active = enabled.geology.sample(positions)
    flat = disabled.geology.sample(positions)
    for name in active.__dataclass_fields__:
        if name not in ("terrain_variation", "elevation"):
            np.testing.assert_array_equal(getattr(active, name), getattr(flat, name))
    expected_variation = enabled.geology.terrain_variation.sample(positions)
    np.testing.assert_allclose(
        active.elevation - flat.elevation, expected_variation, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_array_equal(flat.terrain_variation, np.zeros(len(positions)))

    grouped = enabled.geology.sample(positions)
    assert np.any(grouped.continental_mask)
    assert np.any(~grouped.continental_mask)
    no_overlap = grouped.region_overlap == 0.0
    assert np.any(no_overlap)
    np.testing.assert_array_equal(
        expected_variation[no_overlap],
        enabled.geology.terrain_variation.sample(positions)[no_overlap],
    )
    assert np.any(expected_variation[no_overlap] != 0.0)


def test_world_queries_are_order_split_empty_and_immutable():
    field = generate_world_field(WorldgenConfig(seed=31415))
    positions = _positions()
    whole = field.sample_world(positions)
    order = np.random.default_rng(471).permutation(len(positions))
    reordered = field.sample_world(positions[order])
    split = field.sample_world(positions[:91])
    remainder = field.sample_world(positions[91:])
    empty = field.sample_world(np.empty((0, 3), dtype=np.float64))

    for result, reordered_result in (
        (whole.geology, reordered.geology),
        (whole.climate.circulation, reordered.climate.circulation),
    ):
        for name in result.__dataclass_fields__:
            value = getattr(result, name)
            np.testing.assert_array_equal(value[order], getattr(reordered_result, name))
            assert not value.flags.writeable
    np.testing.assert_array_equal(
        whole.climate.solar_exposure[order], reordered.climate.solar_exposure
    )
    np.testing.assert_array_equal(
        whole.climate.precipitation_tendency[order],
        reordered.climate.precipitation_tendency,
    )
    assert not whole.climate.precipitation_tendency.flags.writeable
    for name in whole.geology.__dataclass_fields__:
        value = getattr(whole.geology, name)
        np.testing.assert_array_equal(
            np.concatenate(
                (getattr(split.geology, name), getattr(remainder.geology, name))
            ),
            value,
        )
        empty_values = getattr(empty.geology, name)
        assert empty_values.shape == (0,)
        assert empty_values.dtype == value.dtype
        assert not empty_values.flags.writeable
    np.testing.assert_array_equal(
        np.concatenate(
            (split.climate.solar_exposure, remainder.climate.solar_exposure)
        ),
        whole.climate.solar_exposure,
    )
    assert empty.climate.solar_exposure.shape == (0,)
    assert not empty.climate.solar_exposure.flags.writeable
    np.testing.assert_array_equal(
        np.concatenate(
            (
                split.climate.precipitation_tendency,
                remainder.climate.precipitation_tendency,
            )
        ),
        whole.climate.precipitation_tendency,
    )
    assert empty.climate.precipitation_tendency.shape == (0,)
    assert not empty.climate.precipitation_tendency.flags.writeable


def test_seeded_world_field_is_reproducible_and_does_not_use_global_rng():
    config = WorldgenConfig(seed=2026)
    positions = _positions()
    np.random.seed(37)
    before = np.random.get_state()
    first = generate_world_field(config)
    sample = first.sample_world(positions)
    after = np.random.get_state()
    repeat = generate_world_field(config)
    repeated_sample = repeat.sample_world(positions)
    other = generate_world_field(replace(config, seed=config.seed + 1))

    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    _assert_arrays_equal(sample.geology, repeated_sample.geology)
    _assert_arrays_equal(sample.climate, repeated_sample.climate)
    np.testing.assert_array_equal(
        first.geology.plate_regions.voronoi.seeds,
        repeat.geology.plate_regions.voronoi.seeds,
    )
    assert not np.array_equal(
        first.geology.plate_regions.voronoi.seeds,
        other.geology.plate_regions.voronoi.seeds,
    )
    assert not np.array_equal(
        sample.geology.plate_ids, other.sample_world(positions).geology.plate_ids
    )


def test_planet_rotation_and_wind_settings_do_not_change_geology_or_elevation():
    config = WorldgenConfig(seed=2026)
    points = _positions()
    original = generate_world_field(config).sample_world(points)
    changed = generate_world_field(
        replace(
            config,
            planet=replace(
                config.planet,
                rotation_axis=(0.0, 2.0, 2.0),
                radius_m=config.planet.radius_m * 2.0,
            ),
            climate=replace(
                config.climate,
                circulation=replace(config.climate.circulation, base_speed_m_s=20.0),
            ),
        )
    ).sample_world(points)
    _assert_arrays_equal(original.geology, changed.geology)
    assert np.any(
        original.climate.circulation.band_strength
        != changed.climate.circulation.band_strength
    )
    assert np.any(
        original.climate.circulation.wind_vectors_m_s
        != changed.climate.circulation.wind_vectors_m_s
    )
    assert np.any(original.climate.solar_exposure != changed.climate.solar_exposure)


def test_orbital_normal_changes_only_solar_exposure():
    config = WorldgenConfig(seed=2026)
    points = _positions()[1:]
    original = generate_world_field(config).sample_world(points)
    altered = generate_world_field(
        replace(config, planet=replace(config.planet, orbital_normal=(1.0, 0.0, 0.0)))
    ).sample_world(points)
    _assert_arrays_equal(original.geology, altered.geology)
    np.testing.assert_array_equal(
        original.climate.circulation.wind_vectors_m_s,
        altered.climate.circulation.wind_vectors_m_s,
    )
    np.testing.assert_array_equal(
        original.climate.precipitation_tendency,
        altered.climate.precipitation_tendency,
    )
    assert np.any(original.climate.solar_exposure != altered.climate.solar_exposure)


def test_precipitation_configuration_does_not_change_geology():
    config = WorldgenConfig(seed=2026)
    points = _positions()[1:]
    original = generate_world_field(config).sample_world(points)
    altered_config = replace(
        config,
        climate=replace(
            config.climate,
            precipitation=replace(
                config.climate.precipitation,
                background=0.55,
                contrast=0.25,
            ),
        ),
    )
    altered = generate_world_field(altered_config).sample_world(points)
    _assert_arrays_equal(original.geology, altered.geology)
    np.testing.assert_array_equal(
        original.climate.circulation.ascent_tendency,
        altered.climate.circulation.ascent_tendency,
    )
    np.testing.assert_array_equal(
        original.climate.solar_exposure, altered.climate.solar_exposure
    )
    assert np.any(
        original.climate.precipitation_tendency
        != altered.climate.precipitation_tendency
    )


def test_planet_radius_does_not_change_dimensionless_solar_exposure():
    config = WorldgenConfig(seed=2026)
    points = _positions()[1:]
    original = generate_world_field(config).sample_world(points)
    altered = generate_world_field(
        replace(
            config,
            planet=replace(config.planet, radius_m=2.0 * config.planet.radius_m),
        )
    ).sample_world(points)
    np.testing.assert_array_equal(
        original.climate.solar_exposure, altered.climate.solar_exposure
    )


def test_elevation_gradient_queries_partition_independently_and_handle_empty_positions():
    config = WorldgenConfig(seed=319)
    config = replace(
        config,
        geology=replace(
            config.geology, plates=replace(config.geology.plates, plate_count=8)
        ),
    )
    elevation = generate_world_field(config).geology.elevation
    points = np.random.default_rng(414).uniform(-0.9, 0.9, (1031, 3))
    whole = elevation.sample_with_gradient(points)
    first = elevation.sample_with_gradient(points[:497])
    last = elevation.sample_with_gradient(points[497:])
    np.testing.assert_array_equal(
        whole.values, np.concatenate((first.values, last.values))
    )
    np.testing.assert_array_equal(
        whole.gradients, np.concatenate((first.gradients, last.gradients))
    )
    empty = elevation.sample_with_gradient(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert not empty.values.flags.writeable
    assert not empty.gradients.flags.writeable


def test_geology_elevation_gradient_and_meter_scaling():
    config = WorldgenConfig(seed=2026)
    config = replace(
        config,
        warp_noise=replace(config.warp_noise, octaves=1),
        geology=replace(
            config.geology,
            ridge_detail=replace(
                config.geology.ridge_detail,
                noise=replace(config.geology.ridge_detail.noise, octaves=1),
            ),
            variation=replace(
                config.geology.variation,
                noise=replace(config.geology.variation.noise, octaves=1),
            ),
        ),
    )
    field = generate_world_field(config)
    points = np.random.default_rng(31).uniform(-0.8, 0.8, (12, 3))
    elevation = field.geology.elevation
    sample = elevation.sample_with_gradient(points)
    step = 3e-4
    numerical = np.column_stack(
        [
            (
                elevation.sample(points + np.eye(3)[axis] * step)
                - elevation.sample(points - np.eye(3)[axis] * step)
            )
            / (2 * step)
            for axis in range(3)
        ]
    )
    np.testing.assert_allclose(
        sample.values, elevation.sample(points), rtol=1e-12, atol=1e-14
    )
    assert np.linalg.norm(sample.gradients - numerical) < 0.01 * np.linalg.norm(
        sample.gradients
    )
    meters = field.sample_elevation_meters_with_gradient(points, radius_m=6_371_000.0)
    larger = field.sample_elevation_meters_with_gradient(points, radius_m=12_742_000.0)
    np.testing.assert_array_equal(larger.values, 2 * meters.values)
    np.testing.assert_array_equal(larger.gradients, 2 * meters.gradients)


def test_independent_relief_views_and_impacts_match_grouped_elevation():
    config = WorldgenConfig(seed=123)
    config = replace(
        config,
        geology=replace(
            config.geology,
            impacts=replace(config.geology.impacts, count=1),
        ),
    )
    active = generate_world_field(config)
    absent = generate_world_field(
        replace(
            config,
            geology=replace(
                config.geology,
                impacts=replace(config.geology.impacts, count=0),
            ),
        )
    )
    direction = active.geology.impact_relief.directions[0]
    tangent = np.cross(direction, np.array([1.0, 0.0, 0.0]))
    tangent /= np.linalg.norm(tangent)
    radius = active.geology.impact_relief.radii[0]
    points = direction + np.array([0.0, 0.3, 0.9, 1.2])[:, None] * radius * tangent
    full = active.geology.sample(points)
    bare = absent.geology.sample(points)
    for name in full.__dataclass_fields__:
        if name not in ("impact_relief", "elevation"):
            np.testing.assert_array_equal(getattr(full, name), getattr(bare, name))
    contribution = full.elevation - bare.elevation
    assert contribution[0] < 0.0
    assert contribution[2] > 0.0
    assert contribution[3] == 0.0
    np.testing.assert_allclose(contribution, full.impact_relief, atol=1e-15)
    np.testing.assert_array_equal(
        active.geology.impact_relief.sample(points), full.impact_relief
    )
    for name in (
        "convergent_relief",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
    ):
        np.testing.assert_array_equal(
            getattr(active.geology, name).sample(points), getattr(full, name)
        )


def test_public_boundary_vector_queries_retain_world_transport():
    field = generate_world_field(WorldgenConfig(seed=2026))
    points = np.random.default_rng(441).uniform(-0.9, 0.9, (64, 3))
    transformed = field.geology.warp.sample_with_jacobian(points)
    source = field.geology._processes.sources.motion.vectors.source.sample(
        transformed.values
    )
    world = field.geology.sample_boundary_vectors(points)
    matrices = transformed.jacobians[world.query_indices]
    np.testing.assert_array_equal(world.region_pairs, source.region_pairs)
    np.testing.assert_allclose(
        np.einsum("nij,nkj->nki", matrices, world.vectors),
        source.vectors,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pushforward_normals(world.normals, matrices),
        source.normals,
        rtol=1e-12,
        atol=1e-12,
    )
    empty = field.geology.sample_boundary_vectors(np.empty((0, 3)))
    assert empty.vectors.shape == (0, 2, 3)
    assert empty.normals.shape == (0, 3)
