from dataclasses import replace

import numpy as np

from src.worldgen.climate.generate import generate_climate_field
from src.worldgen.config import WorldgenConfig
from src.worldgen.hydrology.generate import generate_hydrology_field
from src.worldgen.geometry.differential import pushforward_normals
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from src.worldgen.geology.generate import generate_geology_field
from src.worldgen.geology.inputs import _prepare_inputs, _prepare_inputs_with_gradient
from src.worldgen.geology.subduction_preference import overriding_weights
from src.worldgen.world import WorldField
from test.worldgen.field.shear_fixtures import AnalyticShear


_AMPLITUDE = 0.7


def _world():
    warp = ShearWarpField(
        ShearWarpConfig(iterations=1, amplitude=_AMPLITUDE),
        AnalyticShear("quadratic_x"),
    )
    config = WorldgenConfig(seed=811)
    geology_config = replace(
        config.geology,
        plates=replace(config.geology.plates, plate_count=2),
        crust=replace(config.geology.crust, continental_seeds=1, oceanic_seeds=1),
        polarity=replace(config.geology.polarity, preference_scale=2.0),
    )
    geology = generate_geology_field(
        geology_config,
        warp=warp,
        plate_rng=np.random.default_rng(311),
        crust_rng=np.random.default_rng(413),
        motion_rng=np.random.default_rng(519),
        polarity_rng=np.random.default_rng(617),
        noise_seeds=(31, 37, 41, 43),
        variation_seed=53,
        impact_seed=59,
        volcanism_seed=61,
        erodibility_seed=47,
    )
    return WorldField(
        geology,
        generate_climate_field(
            config.climate, config.planet.rotation_axis, config.planet.orbital_normal
        ),
        generate_hydrology_field(config.hydrology),
    )


def _positions(field):
    candidates = np.random.default_rng(9021).uniform(-1.0, 1.0, size=(1024, 3))
    motion = field.geology._processes.sources.motion.sample(candidates)
    active_queries = np.unique(motion.query_indices)
    return candidates[active_queries[:3]]


def test_generated_interactions_use_transported_vectors_and_normals():
    field = _world()
    source_positions = _positions(field)
    inverse_mapping = field.geology.warp.inverse_with_jacobian(source_positions)
    world_positions = inverse_mapping.values
    mapping = field.geology.warp.sample_with_jacobian(world_positions)
    sources = field.geology._processes.sources
    raw = sources.motion.vectors.source.sample(source_positions)
    prepared = _prepare_inputs(sources, source_positions)
    expected_vectors = np.einsum(
        "nij,nkj->nki", inverse_mapping.jacobians[raw.query_indices], raw.vectors
    )
    expected_normals = pushforward_normals(
        raw.normals, inverse_mapping.jacobians[raw.query_indices]
    )
    boundary = field.geology.sample_boundary_vectors(world_positions)

    np.testing.assert_array_equal(boundary.region_pairs, raw.region_pairs)
    np.testing.assert_allclose(boundary.vectors, expected_vectors, atol=1e-13)
    np.testing.assert_allclose(boundary.normals, expected_normals, atol=1e-13)
    round_trip_vectors = np.einsum(
        "nij,nkj->nki",
        mapping.jacobians[boundary.query_indices],
        boundary.vectors,
    )
    round_trip_normals = pushforward_normals(
        boundary.normals, mapping.jacobians[boundary.query_indices]
    )
    np.testing.assert_allclose(round_trip_vectors, raw.vectors, atol=1e-13)
    np.testing.assert_allclose(round_trip_normals, raw.normals, atol=1e-13)

    preference = field.geology.subduction_preference.sample(world_positions)
    expected_polarity = overriding_weights(
        np.einsum("ni,ni->n", preference[boundary.query_indices], boundary.normals),
        sources.context.pair_signs[
            boundary.region_pairs[:, 0], boundary.region_pairs[:, 1]
        ],
        directed=True,
        config=sources.context.polarity,
    )
    np.testing.assert_allclose(
        prepared.context.b_overrides_weight, expected_polarity, atol=1e-13
    )


def test_transported_motion_and_world_field_derivatives_include_nonuniform_transport():
    field = _world()
    source_positions = _positions(field)
    sources = field.geology._processes.sources
    sampled = _prepare_inputs_with_gradient(sources, source_positions)
    step = 1e-6
    for name in ("opening", "convergence", "divergence", "shear"):
        actual = getattr(sampled.motion, f"{name}_gradients")
        numerical = np.column_stack(
            [
                (
                    getattr(
                        _prepare_inputs(
                            sources, source_positions + np.eye(3)[axis] * step
                        ).motion,
                        name,
                    )
                    - getattr(
                        _prepare_inputs(
                            sources, source_positions - np.eye(3)[axis] * step
                        ).motion,
                        name,
                    )
                )
                / (2 * step)
                for axis in range(3)
            ]
        )
        np.testing.assert_allclose(actual, numerical, rtol=2e-6, atol=2e-8)
    world_positions = field.geology.warp.inverse(source_positions)

    preference_steps = []
    context_steps = {name: [] for name in ("continental_blend", "b_overrides_weight")}
    for axis in np.eye(3):
        positive = _prepare_inputs(sources, source_positions + step * axis)
        negative = _prepare_inputs(sources, source_positions - step * axis)
        preference_steps.append(
            (positive.preference_vectors - negative.preference_vectors) / (2 * step)
        )
        for name in context_steps:
            context_steps[name].append(
                (getattr(positive.context, name) - getattr(negative.context, name))
                / (2 * step)
            )
    numerical_preference = np.stack(preference_steps, axis=-1)
    np.testing.assert_allclose(
        sampled.preference.jacobians,
        numerical_preference,
        rtol=2e-6,
        atol=2e-8,
    )
    for name, columns in context_steps.items():
        numerical = np.column_stack(columns)
        np.testing.assert_allclose(
            getattr(sampled.context, f"{name}_gradients"),
            numerical,
            rtol=2e-6,
            atol=2e-8,
        )

    world_velocity = field.geology.region_velocity.sample_with_jacobian(world_positions)
    numerical_velocity = np.stack(
        [
            (
                field.geology.region_velocity.sample(world_positions + step * axis)
                - field.geology.region_velocity.sample(world_positions - step * axis)
            )
            / (2 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(
        world_velocity.jacobians,
        numerical_velocity,
        rtol=2e-6,
        atol=2e-8,
    )

    for channel in (
        field.geology.convergence,
        field.geology.divergence,
        field.geology.shear,
    ):
        actual = channel.sample_with_gradient(world_positions)
        numerical = np.column_stack(
            [
                (
                    channel.sample(world_positions + np.eye(3)[axis] * step)
                    - channel.sample(world_positions - np.eye(3)[axis] * step)
                )
                / (2 * step)
                for axis in range(3)
            ]
        )
        np.testing.assert_allclose(actual.gradients, numerical, rtol=2e-6, atol=2e-8)
