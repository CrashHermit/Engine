import numpy as np
from src.worldgen.geology.ridge_detail import RidgeDetailConfig, RidgeDetailField

from src.worldgen.field.noise import NoiseConfig
from src.worldgen.config import WorldgenConfig
from src.worldgen.geology.coast import CoastalConfig, CoastalField
from src.worldgen.geology.variation import TerrainVariationConfig, TerrainVariationField
from src.worldgen.geology.volcanism import VolcanicField, VolcanismConfig
from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.rod import RodScalarField
from src.worldgen.generate import generate_world_field


class LinearScalarField:
    def __init__(self, constant, gradient):
        self.constant = constant
        self.gradient = np.asarray(gradient, dtype=np.float64)

    def sample(self, points):
        return self.constant + points @ self.gradient

    def sample_with_gradient(self, points):
        return ScalarSample(
            self.sample(points),
            np.broadcast_to(self.gradient, (len(points), 3)),
        )

    def sample_with_hessian(self, points):
        sample = self.sample_with_gradient(points)
        return ScalarHessianSample(
            sample.values, sample.gradients, np.zeros((len(points), 3, 3))
        )


def _finite_difference(sample, points, step=1e-6):
    gradients = np.empty((len(points), 3), dtype=np.float64)
    for axis in range(3):
        delta = np.zeros_like(points)
        delta[:, axis] = step
        gradients[:, axis] = (sample(points + delta) - sample(points - delta)) / (
            2.0 * step
        )
    return gradients


def test_coastal_gradient_and_hessian_include_material_density_and_width_terms():
    field = CoastalField(
        continental_weight=LinearScalarField(0.53, [0.08, 0.0, -0.04]),
        density_anomaly=LinearScalarField(0.0, [0.0, 0.2, 0.1]),
        influence_span_noise_seeds=(13, 29, 47),
        config=CoastalConfig(),
    )
    points = np.array([[0.13, -0.11, 0.08], [-0.17, 0.19, -0.04]])
    gradient = field.sample_with_gradient(points)
    expected = _finite_difference(field.sample, points, step=1e-4)
    np.testing.assert_allclose(gradient.gradients, expected, rtol=2e-5, atol=2e-7)

    hessian = field.sample_with_hessian(points)
    expected_hessian = np.empty_like(hessian.hessians)
    for axis in range(3):
        delta = np.zeros_like(points)
        delta[:, axis] = 1e-4
        expected_hessian[:, :, axis] = (
            field.sample_with_gradient(points + delta).gradients
            - field.sample_with_gradient(points - delta).gradients
        ) / 2e-4
    np.testing.assert_allclose(hessian.hessians, expected_hessian, rtol=5e-4, atol=2e-6)
    np.testing.assert_allclose(
        hessian.hessians,
        np.swapaxes(hessian.hessians, -1, -2),
        rtol=0.0,
        atol=8 * np.finfo(np.float32).eps * np.max(np.abs(hessian.hessians)),
    )

    empty = field.sample_with_gradient(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    empty_hessian = field.sample_with_hessian(np.empty((0, 3)))
    assert empty_hessian.hessians.shape == (0, 3, 3)


def test_rod_gradient_covers_centerline_caps_support_and_spatial_modulation():
    field = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0]]),
        widths=np.array([0.3]),
        lengths=np.array([1.0]),
        heights=np.array([0.8]),
        taper_fraction=0.2,
        profile_power=2.0,
        width_multiplier=LinearScalarField(1.0, [0.2, 0.0, 0.0]),
        length_multiplier=LinearScalarField(1.0, [-0.1, 0.0, 0.0]),
        height_multiplier=LinearScalarField(1.0, [0.0, 0.15, 0.0]),
    )
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5],
            [0.05, 0.0, 0.06],
            [0.0, 0.0, 0.99],
            [0.34, 0.0, 0.5],
        ]
    )
    sampled = field.sample_with_gradient(points)
    expected = _finite_difference(field.sample, points, step=1e-8)
    np.testing.assert_allclose(sampled.gradients, expected, rtol=2e-4, atol=2e-6)
    np.testing.assert_allclose(sampled.gradients[0, :2], [0.0, 0.0], atol=1e-12)

    empty = field.sample_with_gradient(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)


def test_terrain_variation_gradient_and_empty_query():
    field = TerrainVariationField(TerrainVariationConfig(), noise_seed=119)
    points = np.array([[0.31, -0.14, 0.27], [-0.2, 0.11, 0.42]])
    sampled = field.sample_with_gradient(points)
    # Float32 octave offsets cannot resolve tiny finite-difference displacements.
    expected = _finite_difference(field.sample, points, step=1e-3)
    assert np.linalg.norm(sampled.gradients - expected) < 0.015 * np.linalg.norm(
        sampled.gradients
    )
    empty = field.sample_with_gradient(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    empty_hessian = field.sample_with_hessian(np.empty((0, 3)))
    assert empty_hessian.values.shape == (0,)
    assert empty_hessian.gradients.shape == (0, 3)
    assert empty_hessian.hessians.shape == (0, 3, 3)


def test_ridge_detail_hessian_matches_gradient_through_fold_and_support():
    field = RidgeDetailField(
        noise_seed=814,
        config=RidgeDetailConfig(
            sharpness=3.0, noise=NoiseConfig(octaves=1, base_frequency=1.0)
        ),
    )
    points = np.random.default_rng(17).uniform(-0.8, 0.8, size=(9, 3))
    sampled = field.sample_with_hessian(points)
    step = 1e-4
    numerical = np.stack(
        [
            (
                field.sample_with_gradient(points + step * axis).gradients
                - field.sample_with_gradient(points - step * axis).gradients
            )
            / (2.0 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    # Float32 noise quantization dominates relative errors near zero entries.
    assert np.linalg.norm(sampled.hessians - numerical) < 0.002 * np.linalg.norm(
        sampled.hessians
    )
    np.testing.assert_allclose(
        sampled.hessians,
        sampled.hessians.transpose(0, 2, 1),
        rtol=0.0,
        atol=8 * np.finfo(np.float32).eps * np.max(np.abs(sampled.hessians)),
    )
    assert not sampled.values.flags.writeable
    assert not sampled.gradients.flags.writeable
    assert not sampled.hessians.flags.writeable
    empty = field.sample_with_hessian(np.empty((0, 3)))
    assert empty.values.shape == (0,)
    assert empty.gradients.shape == (0, 3)
    assert empty.hessians.shape == (0, 3, 3)


def test_volcanic_gradient_matches_fixed_world_rods_and_empty_query():
    geology = generate_world_field(WorldgenConfig(seed=2026)).geology
    field = VolcanicField(
        sources=geology._processes.sources,
        noise_seed=7881,
        warp=geology.warp,
        config=VolcanismConfig(candidate_count=128, hotspot_count=5, tectonic_count=5),
    )
    points = np.array([[0.41, -0.12, 0.73], [-0.32, 0.54, 0.26]])
    direction = field.hotspots.directions[0]
    across = np.cross(direction, [0.0, 0.0, 1.0])
    if np.linalg.norm(across) < 1e-8:
        across = np.cross(direction, [0.0, 1.0, 0.0])
    across /= np.linalg.norm(across)
    points = np.vstack(
        (points, 0.5 * direction + 0.3 * field.hotspots.widths[0] * across)
    )
    sampled = field.sample_with_gradient(points)
    for actual, selector in (
        (sampled.strength, lambda value: value.strength),
        (sampled.relief, lambda value: value.relief),
    ):
        expected = _finite_difference(
            lambda q: selector(field.sample(q)), points, step=1e-4
        )
        np.testing.assert_allclose(actual.gradients, expected, rtol=3e-3, atol=3e-6)
    empty = field.sample_with_gradient(np.empty((0, 3)))
    assert empty.strength.gradients.shape == (0, 3)
    assert empty.relief.gradients.shape == (0, 3)
