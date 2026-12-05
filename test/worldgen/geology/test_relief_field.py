from dataclasses import replace

import numpy as np
from scipy.spatial import Voronoi


from src.worldgen.geometry.differential import (
    pullback_covectors,
    pullback_scalar_hessians,
)
from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from src.worldgen.geology.material import WorldMaterialField
from test.worldgen.field.shear_fixtures import AnalyticShear
from src.worldgen.geology.elevation import (
    _sample_source_components,
    _sample_source_components_with_gradient,
)
from src.worldgen.geology.inputs import (
    _prepare_inputs,
    _prepare_inputs_with_gradient,
)


def test_geology_sample_is_flat_and_public_fields_match_grouped_channels():
    world = generate_world_field(WorldgenConfig(seed=2026))
    geology = world.geology
    points = np.random.default_rng(73).uniform(-1.4, 1.4, size=(1307, 3))
    sample = geology.sample(points)

    grouped = world.sample_world(points).geology
    for name in sample.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(sample, name), getattr(grouped, name))
    assert not hasattr(sample, "result")
    assert not hasattr(world.sample_world(points), "elevation")
    np.testing.assert_array_equal(geology.elevation.sample(points), sample.elevation)
    np.testing.assert_array_equal(
        geology.material.sample(points).continental_weight, sample.continental_weight
    )
    np.testing.assert_array_equal(
        geology.continental_weight.sample(points), sample.continental_weight
    )
    crust = geology.crust.sample(points)
    np.testing.assert_array_equal(crust.region_ids, sample.crust_region_ids)
    np.testing.assert_array_equal(crust.continental, sample.continental_mask)

    for name in (
        "convergence",
        "divergence",
        "shear",
        "coastal_elevation",
        "convergent_relief",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
        "tectonic_relief",
        "volcanic_relief",
        "impact_relief",
        "terrain_variation",
    ):
        np.testing.assert_array_equal(
            getattr(geology, name).sample(points), getattr(sample, name)
        )


def test_geology_public_material_and_motion_are_independent_of_relief_settings():
    config = WorldgenConfig(seed=2026)
    altered = replace(
        config,
        geology=replace(
            config.geology,
            convergence=replace(
                config.geology.convergence,
                collision=replace(
                    config.geology.convergence.collision,
                    profile=replace(
                        config.geology.convergence.collision.profile,
                        height_percent=2.0
                        * config.geology.convergence.collision.profile.height_percent,
                    ),
                ),
            ),
        ),
    )
    baseline = generate_world_field(config)
    changed = generate_world_field(altered)
    points = np.random.default_rng(91).uniform(-1.2, 1.2, size=(129, 3))

    for field_name in (
        "material",
        "continental_weight",
        "density",
        "erodibility",
        "convergence",
        "divergence",
        "shear",
    ):
        left = getattr(baseline.geology, field_name).sample(points)
        right = getattr(changed.geology, field_name).sample(points)
        if hasattr(left, "continental_weight"):
            for channel in left.__dataclass_fields__:
                np.testing.assert_array_equal(
                    getattr(left, channel), getattr(right, channel)
                )
        else:
            np.testing.assert_array_equal(left, right)

    assert np.any(
        baseline.geology.convergent_relief.sample(points)
        != changed.geology.convergent_relief.sample(points)
    )


def test_ridge_detail_blend_changes_only_collision_relief():
    config = WorldgenConfig(seed=123)
    plain_config = replace(
        config,
        geology=replace(
            config.geology,
            ridge_detail=replace(config.geology.ridge_detail, blend=0.0),
        ),
    )
    detailed = generate_world_field(config)
    plain = generate_world_field(plain_config)
    points = np.random.default_rng(2026).uniform(-1.4, 1.4, size=(1307, 3))
    detailed_sample = detailed.geology.sample(points)
    plain_sample = plain.geology.sample(points)
    assert np.any(detailed_sample.convergent_relief != plain_sample.convergent_relief)
    for name in (
        "coastal_elevation",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
        "terrain_variation",
        "volcanic_relief",
        "impact_relief",
        "convergence",
        "divergence",
        "shear",
    ):
        np.testing.assert_array_equal(
            getattr(detailed_sample, name), getattr(plain_sample, name)
        )
    np.testing.assert_array_equal(
        detailed.geology.convergent_relief.sample(points),
        detailed_sample.convergent_relief,
    )


def test_prepared_source_inputs_preserve_junction_components_and_gradients():
    geology = generate_world_field(WorldgenConfig(seed=2026)).geology
    processes = geology._processes
    candidates = np.random.default_rng(37).uniform(-1.5, 1.5, size=(128, 3))
    candidate_inputs = _prepare_inputs(processes.sources, candidates)
    counts = np.bincount(
        candidate_inputs.motion.query_indices, minlength=len(candidates)
    )
    interior = candidates[np.flatnonzero(counts == 0)[0]]
    vertices = Voronoi(geology.plate_regions.voronoi.seeds).vertices
    junction = vertices[np.argmin(np.linalg.norm(vertices, axis=1))]
    source_positions = np.vstack(
        ([0.0, 0.0, 0.0], [2.1, -1.8, 0.7], interior, junction, candidates)
    )
    backing = np.repeat(source_positions, 2, axis=0)
    backing.setflags(write=False)
    source_positions = backing[::2]
    original = source_positions.copy()
    full = _sample_source_components(processes, source_positions)
    full_gradient = _sample_source_components_with_gradient(processes, source_positions)
    assert (
        len(
            _prepare_inputs(
                processes.sources, source_positions[2:3]
            ).motion.query_indices
        )
        == 0
    )
    assert (
        len(
            _prepare_inputs(
                processes.sources, source_positions[3:4]
            ).motion.query_indices
        )
        >= 3
    )

    row_groups = (
        np.arange(len(source_positions)),
        np.array([3, 0, 2, 1, 3]),
        np.arange(0, 41),
        np.arange(41, len(source_positions)),
        np.empty(0, dtype=np.int64),
    )
    for rows in row_groups:
        query = (
            source_positions
            if len(rows) == len(source_positions)
            else source_positions[rows]
        )
        prepared = _prepare_inputs(processes.sources, query)
        prepared_gradient = _prepare_inputs_with_gradient(processes.sources, query)
        actual = _sample_source_components(processes, query, prepared=prepared)
        direct = _sample_source_components(processes, query)
        actual_gradient = _sample_source_components_with_gradient(
            processes, query, prepared=prepared_gradient
        )
        direct_gradient = _sample_source_components_with_gradient(processes, query)
        for name in full.__dataclass_fields__:
            value = getattr(actual, name)
            derivative = getattr(actual_gradient, name)
            np.testing.assert_array_equal(value, getattr(full, name)[rows])
            np.testing.assert_array_equal(value, getattr(direct, name))
            np.testing.assert_array_equal(
                derivative.values, getattr(full_gradient, name).values[rows]
            )
            np.testing.assert_allclose(
                derivative.gradients,
                getattr(full_gradient, name).gradients[rows],
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                derivative.gradients,
                getattr(direct_gradient, name).gradients,
                rtol=1e-12,
                atol=1e-12,
            )
            assert value.shape == (len(query),)
            assert derivative.gradients.shape == (len(query), 3)
            assert not value.flags.writeable
            assert not derivative.values.flags.writeable
            assert not derivative.gradients.flags.writeable
    np.testing.assert_array_equal(source_positions, original)


def test_collision_height_change_isolated_on_continental_and_oceanic_fields():
    base = WorldgenConfig(seed=211)
    crust = base.geology.crust
    region_count = crust.continental_seeds + crust.oceanic_seeds

    def with_crust_labels(config, continental_count):
        return replace(
            config,
            geology=replace(
                config.geology,
                crust=replace(
                    config.geology.crust,
                    continental_seeds=continental_count,
                    oceanic_seeds=region_count - continental_count,
                ),
                volcanism=replace(
                    config.geology.volcanism,
                    hotspot_count=0,
                    tectonic_count=0,
                ),
            ),
        )

    def doubled_collision_height(config):
        collision = config.geology.convergence.collision
        return replace(
            config,
            geology=replace(
                config.geology,
                convergence=replace(
                    config.geology.convergence,
                    collision=replace(
                        collision,
                        profile=replace(
                            collision.profile,
                            height_percent=2.0 * collision.profile.height_percent,
                        ),
                    ),
                ),
            ),
        )

    continental_config = with_crust_labels(base, region_count)
    continental = generate_world_field(continental_config).geology
    world_points = np.random.default_rng(811).uniform(-1.2, 1.2, size=(4096, 3))
    source_positions = continental.warp.sample(world_points)
    prepared = _prepare_inputs(continental._processes.sources, source_positions)
    context = prepared.context
    profile_width = continental.config.convergence.collision.profile.width_fraction
    candidate_pairs = np.flatnonzero(
        (context.continental_blend == 1.0)
        & (context.convergence > 0.0)
        & (context.influence > 0.0)
        & (context.influence < 1.0)
        & (np.abs(context.plane_distance) < profile_width)
    )
    assert len(candidate_pairs) > 0
    point = world_points[prepared.motion.query_indices[candidate_pairs[0]]][None, :]

    continental_changed = generate_world_field(
        doubled_collision_height(continental_config)
    ).geology
    original_relief = continental.convergent_relief.sample(point)
    changed_relief = continental_changed.convergent_relief.sample(point)
    assert original_relief[0] != 0.0
    np.testing.assert_allclose(
        changed_relief, 2.0 * original_relief, rtol=1e-13, atol=1e-13
    )

    assert np.all(continental.material.sample(point).continental_weight == 1.0)
    np.testing.assert_array_equal(
        continental.plate_regions.sample(point).owner_seed_id,
        continental_changed.plate_regions.sample(point).owner_seed_id,
    )
    np.testing.assert_array_equal(
        continental.crust.sample(point).continental,
        continental_changed.crust.sample(point).continental,
    )
    np.testing.assert_array_equal(
        continental.material.sample(point).continental_weight,
        continental_changed.material.sample(point).continental_weight,
    )
    np.testing.assert_array_equal(
        continental.convergence.sample(point),
        continental_changed.convergence.sample(point),
    )
    np.testing.assert_array_equal(
        continental.divergence.sample(point),
        continental_changed.divergence.sample(point),
    )
    np.testing.assert_array_equal(
        continental.shear.sample(point), continental_changed.shear.sample(point)
    )

    oceanic_config = with_crust_labels(base, 0)
    oceanic = generate_world_field(oceanic_config).geology
    oceanic_changed = generate_world_field(
        doubled_collision_height(oceanic_config)
    ).geology
    assert np.all(oceanic.material.sample(point).continental_weight == 0.0)
    np.testing.assert_array_equal(
        oceanic.convergent_relief.sample(point),
        oceanic_changed.convergent_relief.sample(point),
    )


def test_world_material_derivatives_are_pulled_back_analytically():
    geology = generate_world_field(WorldgenConfig(seed=31415)).geology
    points = np.array([[0.21, -0.17, 0.32], [-0.34, 0.23, 0.19]], dtype=np.float64)
    sample, gradients = geology.material.sample_with_gradient(points)
    hessian_sample, hessian_gradients, hessians = geology.material.sample_with_hessian(
        points
    )
    np.testing.assert_array_equal(
        sample.continental_weight, hessian_sample.continental_weight
    )
    source = geology._processes.sources.material
    mapping = geology.warp.sample_with_hessian(points)
    source_sample, source_gradients, source_hessians = source.sample_with_hessian(
        mapping.values
    )
    np.testing.assert_array_equal(
        sample.continental_weight, source_sample.continental_weight
    )
    np.testing.assert_allclose(
        gradients,
        pullback_covectors(source_gradients, mapping.jacobians),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        hessians,
        pullback_scalar_hessians(
            source_gradients, source_hessians, mapping.jacobians, mapping.hessians
        ),
        rtol=1e-12,
        atol=1e-12,
    )

    # Isolate nonlinear composition from native float32 noise coordinates.
    warp = ShearWarpField(
        ShearWarpConfig(iterations=2, amplitude=0.2), AnalyticShear("sinusoidal")
    )
    material = WorldMaterialField(source, warp)
    _, analytic_gradients, analytic_hessians = material.sample_with_hessian(points)
    assert np.any(analytic_gradients != 0.0)
    step = 1e-6
    finite_gradients = np.column_stack(
        [
            (
                material.sample(points + step * axis).continental_weight
                - material.sample(points - step * axis).continental_weight
            )
            / (2.0 * step)
            for axis in np.eye(3)
        ]
    )
    np.testing.assert_allclose(
        analytic_gradients, finite_gradients, rtol=1e-6, atol=1e-8
    )
    finite_hessians = np.stack(
        [
            (
                material.sample_with_gradient(points + step * axis)[1]
                - material.sample_with_gradient(points - step * axis)[1]
            )
            / (2.0 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(analytic_hessians, finite_hessians, rtol=1e-6, atol=1e-7)
    assert not gradients.flags.writeable
    assert not hessian_gradients.flags.writeable
    assert not hessians.flags.writeable
