import numpy as np

from src.worldgen.field.compose import WarpedScalarField
from src.worldgen.field.volume import SphericalVolumeConfig, SphericalVolumeField
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from test.worldgen.field.shear_fixtures import AnalyticShear


def test_volume_is_filled_with_compact_c2_radial_transition():
    field = SphericalVolumeField(
        SphericalVolumeConfig(radius=2.0, transition_width=1.0)
    )
    points = np.array([[r, 0.0, 0.0] for r in (0.0, 1.0, 1.5, 2.0, 2.5, 9.0)])
    sample = field.sample_with_hessian(points)
    np.testing.assert_array_equal(sample.values, [1.0, 1.0, 1.0, 0.5, 0.0, 0.0])
    np.testing.assert_array_equal(sample.gradients[[0, 1, 2, 4, 5]], 0.0)
    np.testing.assert_array_equal(sample.hessians[[0, 1, 2, 4, 5]], 0.0)
    assert sample.gradients[3, 0] < 0.0
    assert sample.hessians[3, 1, 1] < 0.0  # Curved level sets, not a planar ramp.
    np.testing.assert_array_equal(field.sample(points), sample.values)
    np.testing.assert_array_equal(
        field.sample_with_gradient(points).gradients, sample.gradients
    )
    for radius in (1.5, 2.5):
        near = field.sample_with_hessian(
            np.array([[radius - 1e-7, 0, 0], [radius + 1e-7, 0, 0]])
        )
        np.testing.assert_allclose(near.gradients, 0.0, atol=1e-11)
        np.testing.assert_allclose(near.hessians, 0.0, atol=1e-5)


def test_translated_volume_and_warp_composition_have_analytic_derivatives():
    center = np.array([0.3, -0.2, 0.1])
    source = SphericalVolumeField(
        SphericalVolumeConfig(radius=1.0, transition_width=0.8, center=tuple(center))
    )
    warp = ShearWarpField(
        ShearWarpConfig(iterations=2, amplitude=0.1), AnalyticShear("sinusoidal")
    )
    field = WarpedScalarField(source, warp)
    points = np.array([[0.9, 0.3, 0.4], [-0.4, 0.4, -0.2]])
    step = 1e-5
    for f in (source, field):
        sample = f.sample_with_hessian(points)
        assert np.any(sample.gradients != 0.0)
        numeric_gradient = np.column_stack(
            [
                (f.sample(points + step * a) - f.sample(points - step * a)) / (2 * step)
                for a in np.eye(3)
            ]
        )
        numeric_hessian = np.stack(
            [
                (
                    f.sample_with_gradient(points + step * a).gradients
                    - f.sample_with_gradient(points - step * a).gradients
                )
                / (2 * step)
                for a in np.eye(3)
            ],
            axis=-1,
        )
        np.testing.assert_allclose(
            sample.gradients, numeric_gradient, rtol=1e-7, atol=1e-8
        )
        np.testing.assert_allclose(
            sample.hessians, numeric_hessian, rtol=1e-7, atol=1e-8
        )
    np.testing.assert_array_equal(source.sample(center[None, :]), [1.0])
    offsets = np.array([[0.9, 0, 0], [0, -0.9, 0], [0, 0, 0.9]])
    np.testing.assert_allclose(
        source.sample(center + offsets), source.sample(center - offsets)
    )


def test_volume_queries_are_readonly_empty_and_order_independent():
    field = SphericalVolumeField()
    backing = np.random.default_rng(31).uniform(-1.2, 1.2, (34, 3))
    points = backing[::2]
    stored = backing.copy()
    result = field.sample_with_hessian(points)
    order = np.array([8, 0, 8, 2])
    selected = field.sample_with_hessian(points[order])
    empty = field.sample_with_hessian(np.empty((0, 3)))
    for name, shape in (
        ("values", (0,)),
        ("gradients", (0, 3)),
        ("hessians", (0, 3, 3)),
    ):
        np.testing.assert_array_equal(
            getattr(selected, name), getattr(result, name)[order]
        )
        assert getattr(empty, name).shape == shape
        assert getattr(empty, name).dtype == np.float64
        assert not getattr(result, name).flags.writeable
        assert not getattr(empty, name).flags.writeable
    np.testing.assert_array_equal(backing, stored)
