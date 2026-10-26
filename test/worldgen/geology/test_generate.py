from dataclasses import replace

import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.field.compose import WarpedScalarField
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from src.worldgen.geology.material import WorldMaterialField
from test.worldgen.field.shear_fixtures import AnalyticShear
from src.worldgen.geology.density import CrustDensityConfig, CrustDensityField


def test_continuous_geology_field_is_seeded_and_samples_arbitrary_positions():
    config = WorldgenConfig(seed=123)
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.7, 0.2, -0.4], [-0.3, 1.2, 0.8]],
        dtype=np.float64,
    )
    first = generate_world_field(config)
    second = generate_world_field(config)
    other = generate_world_field(WorldgenConfig(seed=124))

    sample = first.geology.sample(positions)
    repeated = second.geology.sample(positions)
    different = other.geology.sample(positions)
    for name in sample.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(sample, name), getattr(repeated, name))
        assert not getattr(sample, name).flags.writeable
    assert not np.array_equal(sample.plate_ids, different.plate_ids)
    assert sample.plate_ids.dtype == np.int64
    assert sample.crust_region_ids.dtype == np.int64
    assert sample.continental_mask.dtype == bool


def test_field_generation_preserves_global_numpy_random_state():
    np.random.seed(77)
    before = np.random.get_state()
    field = generate_world_field(WorldgenConfig(seed=123))
    field.geology.sample(np.array([[0.0, 0.0, 0.0]]))
    after = np.random.get_state()

    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_world_material_and_density_gradients_match_finite_differences():
    geology = generate_world_field(WorldgenConfig(seed=31415)).geology
    # Isolate coordinate composition from float32 noise-coordinate quantization.
    warp = ShearWarpField(
        ShearWarpConfig(iterations=2, amplitude=0.2), AnalyticShear("sinusoidal")
    )
    material = WorldMaterialField(geology._processes.sources.material, warp)
    points = np.array([[0.21, -0.17, 0.32], [-0.34, 0.23, 0.19]])
    _, gradients = material.sample_with_gradient(points)
    step = 1e-6
    numerical = np.column_stack(
        [
            (
                material.sample(points + step * axis).continental_weight
                - material.sample(points - step * axis).continental_weight
            )
            / (2.0 * step)
            for axis in np.eye(3)
        ]
    )
    assert np.any(gradients != 0.0)
    np.testing.assert_allclose(gradients, numerical, rtol=1e-6, atol=1e-8)

    density = WarpedScalarField(geology._processes.density, warp)
    point = np.array([[0.03, 0.08, -0.02]])
    sample = density.sample_with_gradient(point)
    # The native noise uses float32 coordinates; resolve its spatial variation.
    step = 1e-3
    numerical = np.column_stack(
        [
            (density.sample(point + step * axis) - density.sample(point - step * axis))
            / (2.0 * step)
            for axis in np.eye(3)
        ]
    )
    np.testing.assert_allclose(sample.gradients, numerical, rtol=2e-4, atol=2e-6)


def test_coastal_density_setting_changes_only_coastal_contribution():
    base_config = WorldgenConfig(seed=2718)
    uniform_config = replace(
        base_config,
        geology=replace(
            base_config.geology,
            density=replace(base_config.geology.density, variation_strength=0.0),
        ),
    )
    varied = generate_world_field(base_config)
    uniform = generate_world_field(uniform_config)
    positions = np.random.default_rng(991).uniform(-0.9, 0.9, size=(96, 3))

    varied_sample = varied.geology.sample(positions)
    uniform_sample = uniform.geology.sample(positions)
    for name in varied_sample.__dataclass_fields__:
        if name not in ("coastal_elevation", "elevation"):
            np.testing.assert_array_equal(
                getattr(varied_sample, name), getattr(uniform_sample, name)
            )
    assert np.any(varied_sample.coastal_elevation != uniform_sample.coastal_elevation)
    assert np.any(
        varied.geology.density.sample(positions)
        != uniform.geology.density.sample(positions)
    )


def test_public_geology_fields_match_grouped_values_and_empty_shapes():
    geology = generate_world_field(WorldgenConfig(seed=701)).geology
    positions = np.array(
        [[0.04, 0.08, -0.02], [-0.17, 0.11, 0.21], [0.23, -0.19, 0.07]]
    )
    sample = geology.sample(positions)
    material = geology.material.sample(positions)
    np.testing.assert_array_equal(
        sample.continental_weight, material.continental_weight
    )
    crust = geology.crust.sample(positions)
    np.testing.assert_array_equal(sample.crust_region_ids, crust.region_ids)
    np.testing.assert_array_equal(sample.continental_mask, crust.continental)
    for name in ("convergence", "divergence", "shear"):
        np.testing.assert_array_equal(
            getattr(sample, name), getattr(geology, name).sample(positions)
        )

    empty = np.empty((0, 3), dtype=np.float64)
    empty_sample = geology.sample(empty)
    for name in empty_sample.__dataclass_fields__:
        values = getattr(empty_sample, name)
        assert values.shape == (0,)
        assert not values.flags.writeable
    empty_material = geology.material.sample(empty)
    assert empty_material.continental_weight.shape == (0,)
    empty_gradient = geology.material.sample_with_gradient(empty)
    assert empty_gradient[1].shape == (0, 3)


def test_source_material_and_density_gradients_keep_strict_finite_difference_oracles():
    geology = generate_world_field(WorldgenConfig(seed=321)).geology
    source_material = geology._processes.sources.material
    source_density = geology._processes.density
    point = np.array([[0.03, 0.08, -0.02]], dtype=np.float64)

    _, material_gradients = source_material.sample_with_gradient(point)
    material_step = 1e-5
    for axis in range(3):
        offset = np.zeros_like(point)
        offset[0, axis] = material_step
        positive = source_material.sample(point + offset).continental_weight[0]
        negative = source_material.sample(point - offset).continental_weight[0]
        numerical = (positive - negative) / (2.0 * material_step)
        np.testing.assert_allclose(
            material_gradients[0, axis], numerical, rtol=2e-4, atol=2e-6
        )

    density_gradient = source_density.sample_with_gradient(point)
    density_step = 2e-3
    for axis in range(3):
        offset = np.zeros_like(point)
        offset[0, axis] = density_step
        positive = source_density.sample(point + offset)[0]
        negative = source_density.sample(point - offset)[0]
        outer_positive = source_density.sample(point + 2.0 * offset)[0]
        outer_negative = source_density.sample(point - 2.0 * offset)[0]
        numerical = (
            8.0 * (positive - negative) - (outer_positive - outer_negative)
        ) / (12.0 * density_step)
        np.testing.assert_allclose(
            density_gradient.gradients[0, axis], numerical, rtol=2e-4, atol=2e-6
        )


def test_crust_density_zero_strength_and_empty_samples_are_zero():
    field = CrustDensityField(CrustDensityConfig(variation_strength=0.0), noise_seed=17)
    positions = np.array([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]])

    values = field.sample(positions)
    sample = field.sample_with_gradient(positions)
    np.testing.assert_array_equal(values, np.zeros(2))
    np.testing.assert_array_equal(sample.values, np.zeros(2))
    np.testing.assert_array_equal(sample.gradients, np.zeros((2, 3)))
    assert values.dtype == np.float64
    assert not values.flags.writeable

    empty = np.empty((0, 3), dtype=np.float64)
    empty_values = field.sample(empty)
    empty_sample = field.sample_with_gradient(empty)
    assert empty_values.shape == (0,)
    assert empty_sample.values.shape == (0,)
    assert empty_sample.gradients.shape == (0, 3)
    assert empty_values.dtype == np.float64
    assert empty_sample.gradients.dtype == np.float64
