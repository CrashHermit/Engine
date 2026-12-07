import numpy as np
from src.worldgen.geometry.differential import (
    pullback_covectors,
    pullback_scalar_hessians,
)
from src.worldgen.geology.elevation import _sample_source_components_with_hessian
from src.worldgen.geology.inputs import _prepare_inputs, _prepare_inputs_with_hessian


from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field


def test_elevation_hessians_match_independent_relief_views_and_warp_pullback():
    geology = generate_world_field(WorldgenConfig(seed=2026)).geology
    elevation = geology.elevation
    points = np.random.default_rng(805).uniform(-1.3, 1.3, size=(3, 3))

    mapping = geology.warp.sample_with_hessian(points)
    prepared = _prepare_inputs_with_hessian(geology._processes.sources, mapping.values)
    source = _sample_source_components_with_hessian(
        geology._processes, mapping.values, prepared=prepared
    )
    named = elevation.sample_components_with_hessian(points)
    gradient = elevation.sample_components_with_gradient(points)
    total = elevation.sample_with_hessian(points)

    source_channels = (
        "coastal_elevation",
        "convergent_relief",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
        "tectonic_relief",
    )
    for name in source_channels:
        sample = getattr(named, name)
        source_sample = getattr(source, name)
        np.testing.assert_array_equal(sample.values, source_sample.values)
        np.testing.assert_allclose(
            sample.gradients,
            pullback_covectors(source_sample.gradients, mapping.jacobians),
            rtol=1e-11,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            sample.hessians,
            pullback_scalar_hessians(
                source_sample.gradients,
                source_sample.hessians,
                mapping.jacobians,
                mapping.hessians,
            ),
            rtol=1e-11,
            atol=1e-12,
        )
        independent = getattr(geology, name).sample_with_hessian(points)
        np.testing.assert_array_equal(sample.values, independent.values)
        np.testing.assert_allclose(
            sample.gradients, independent.gradients, rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            sample.hessians, independent.hessians, rtol=1e-11, atol=1e-12
        )

    for name in named.__dataclass_fields__:
        sample = getattr(named, name)
        gradient_sample = getattr(gradient, name)
        assert sample.values.shape == (len(points),)
        assert sample.gradients.shape == (len(points), 3)
        assert sample.hessians.shape == (len(points), 3, 3)
        assert not sample.values.flags.writeable
        assert not sample.gradients.flags.writeable
        assert not sample.hessians.flags.writeable
        np.testing.assert_allclose(
            sample.values, gradient_sample.values, rtol=1e-14, atol=1e-16
        )
        np.testing.assert_allclose(
            sample.gradients, gradient_sample.gradients, rtol=1e-11, atol=1e-12
        )
    np.testing.assert_array_equal(total.values, named.elevation.values)
    np.testing.assert_array_equal(total.gradients, named.elevation.gradients)
    np.testing.assert_array_equal(total.hessians, named.elevation.hessians)


def test_no_local_pair_still_uses_regional_tectonic_relief():
    geology = generate_world_field(WorldgenConfig(seed=2026)).geology
    candidates = np.random.default_rng(317).uniform(-1.4, 1.4, size=(1307, 3))
    source_positions = geology.warp.sample(candidates)
    prepared_values = _prepare_inputs(geology._processes.sources, source_positions)
    counts = np.bincount(
        prepared_values.motion.query_indices, minlength=len(candidates)
    )
    index = np.flatnonzero(counts == 0)[0]
    point = candidates[index : index + 1]

    mapping = geology.warp.sample_with_hessian(point)
    prepared = _prepare_inputs_with_hessian(geology._processes.sources, mapping.values)
    assert len(prepared.motion.query_indices) == 0
    source = _sample_source_components_with_hessian(
        geology._processes, mapping.values, prepared=prepared
    )
    named = geology.elevation.sample_components_with_hessian(point)
    for name in (
        "coastal_elevation",
        "convergent_relief",
        "divergent_relief",
        "transform_relief",
        "shear_relief",
        "tectonic_relief",
    ):
        source_sample = getattr(source, name)
        actual = getattr(named, name)
        np.testing.assert_array_equal(actual.values, source_sample.values)
        np.testing.assert_allclose(
            actual.gradients,
            pullback_covectors(source_sample.gradients, mapping.jacobians),
            rtol=1e-11,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            actual.hessians,
            pullback_scalar_hessians(
                source_sample.gradients,
                source_sample.hessians,
                mapping.jacobians,
                mapping.hessians,
            ),
            rtol=1e-11,
            atol=1e-12,
        )
    regional = geology._processes.regional.sample_source_hessian(mapping.values)
    assert np.any(regional.values)
    np.testing.assert_allclose(source.tectonic_relief.values, regional.values)
    np.testing.assert_allclose(source.tectonic_relief.gradients, regional.gradients)
    np.testing.assert_allclose(source.tectonic_relief.hessians, regional.hessians)


def test_elevation_hessian_queries_return_typed_readonly_empty_samples():

    world = generate_world_field(WorldgenConfig(seed=2026))
    elevation = world.geology.elevation
    points = np.empty((0, 3), dtype=np.float64)
    total = elevation.sample_with_hessian(points)
    named = elevation.sample_components_with_hessian(points)

    assert total.values.shape == (0,)
    assert total.gradients.shape == (0, 3)
    assert total.hessians.shape == (0, 3, 3)
    for values in (total.values, total.gradients, total.hessians):
        assert values.dtype == np.float64
        assert not values.flags.writeable
    for name in named.__dataclass_fields__:
        sample = getattr(named, name)
        assert sample.values.shape == (0,)
        assert sample.gradients.shape == (0, 3)
        assert sample.hessians.shape == (0, 3, 3)
        for values in (sample.values, sample.gradients, sample.hessians):
            assert values.dtype == np.float64
            assert not values.flags.writeable
