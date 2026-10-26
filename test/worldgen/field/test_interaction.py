import numpy as np

from src.worldgen.field.boundary_motion import BoundaryMotionConfig, BoundaryMotionField
from src.worldgen.field.boundary_vector import BoundaryVectorField
from src.worldgen.field.compose import WarpedScalarField
from src.worldgen.field.interaction import (
    ConvergenceField,
    DivergenceField,
    ShearField,
)
from src.worldgen.field.interaction import BoundaryInteractionField
from src.worldgen.field.motion import RegionRotationField
from src.worldgen.field.region_influence import (
    RegionInfluenceConfig,
    RegionInfluenceField,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.field.regions import WarpedVoronoiField
from src.worldgen.field.voronoi import VoronoiField3D
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from test.worldgen.field.shear_fixtures import AnalyticShear

from test.worldgen.field.vector_fixtures import ConstantRegionVectors


def _interaction(seeds, omega, width=0.25, warp=None):
    warp = warp or ShearWarpField(ShearWarpConfig(iterations=0), AnalyticShear("zero"))
    regions = WarpedVoronoiField(warp, VoronoiField3D(np.asarray(seeds, dtype=float)))
    influence = RegionInfluenceField(
        regions.voronoi, RegionInfluenceConfig(transition_half_width=width)
    )
    overlap = RegionOverlapField(influence)
    rotations = RegionRotationField(regions.voronoi, np.asarray(omega, dtype=float))
    motion = BoundaryMotionField(
        BoundaryVectorField(overlap, rotations),
        config=BoundaryMotionConfig(opening_smoothing_width=0.01),
    )
    return regions, BoundaryInteractionField(motion)


def test_junction_keeps_convergence_and_divergence_as_independent_channels():
    seeds = np.array([[-1, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=float)
    warp = ShearWarpField(ShearWarpConfig(iterations=0), AnalyticShear("zero"))
    regions = WarpedVoronoiField(warp, VoronoiField3D(seeds))
    influence = RegionInfluenceField(
        regions.voronoi, RegionInfluenceConfig(transition_half_width=0.25)
    )
    overlap = RegionOverlapField(influence)
    vectors = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0]], dtype=float)

    motion = BoundaryMotionField(
        BoundaryVectorField(overlap, ConstantRegionVectors(vectors))
    )
    field = BoundaryInteractionField(motion)
    points = np.array([[0, 0.75, 0.0]])
    sample = field.sample(points)
    np.testing.assert_allclose(sample.convergence, [4 / 9 * 3 / np.sqrt(5)])
    np.testing.assert_allclose(sample.divergence, [4.0 / 9.0])
    raw_sliding = 4.0 / 9.0 * 4.0 / np.sqrt(5)
    assert raw_sliding - 0.02 < sample.shear[0] < raw_sliding
    for component, values in zip(
        (ConvergenceField(field), DivergenceField(field), ShearField(field)),
        (sample.convergence, sample.divergence, sample.shear),
        strict=True,
    ):
        np.testing.assert_array_equal(values, component.sample(points))


def test_equal_region_velocities_have_zero_shear_and_smooth_opening_channels():
    seeds = np.array([[-1, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=float)
    _, field = _interaction(seeds, [[0, 0, 1]] * 3, width=0.5)
    points = np.array([[0, 0.75, 0.0]])
    assert np.any(field.motion.sample(points).influence > 0.0)
    np.testing.assert_array_equal(ShearField(field).sample(points), [0.0])
    neutral = field.motion.config.opening_smoothing_width * np.log(2.0) * (4.0 / 3.0)
    np.testing.assert_allclose(ConvergenceField(field).sample(points), [neutral])
    np.testing.assert_allclose(DivergenceField(field).sample(points), [neutral])


def test_warped_scalar_component_equals_source_component_at_warped_query():
    warp = ShearWarpField(
        ShearWarpConfig(iterations=1, amplitude=1), AnalyticShear("linear_x")
    )
    regions, field = _interaction(
        [[-1, 0, 0], [1, 0, 0]], [[0, 0, 1], [0, 0, 2]], warp=warp
    )
    world_points = np.array(
        [[-1, 1, 0], [-0.75, 1, 0], [-0.5, 1, 0], [0, 1, 0], [0.1, 0.3, 0.7]]
    )
    source_points = warp.sample(world_points)
    for component in (
        ConvergenceField(field),
        DivergenceField(field),
        ShearField(field),
    ):
        source_values = component.sample(source_points)
        world_field = WarpedScalarField(component, warp)
        np.testing.assert_allclose(world_field.sample(world_points), source_values)


def test_interaction_empty_and_far_queries_are_zero():
    _, field = _interaction([[-1, 0, 0], [1, 0, 0]], [[0, 0, 1], [0, 0, 2]])
    points = np.array([[20.0, 20.0, 20.0]])
    components = (
        ConvergenceField(field),
        DivergenceField(field),
        ShearField(field),
    )
    for component in components:
        values = component.sample(points)
        np.testing.assert_array_equal(values, [0])
        assert not values.flags.writeable
        assert component.sample(np.empty((0, 3))).shape == (0,)


def test_motion_and_dense_interaction_hessians_match_gradient_differences():
    seeds = np.array([[-1, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=float)
    _, field = _interaction(
        seeds,
        [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.5, -0.25, 0.0]],
        width=0.5,
    )
    points = np.array([[0.13, 0.69, 0.17], [-0.2, 0.6, 0.12]])
    motion = field.motion.sample_with_hessian(points)
    assert motion.opening.hessians.shape == (len(motion.query_indices), 3, 3)
    assert motion.normals.hessians.shape == (len(motion.query_indices), 3, 3, 3)
    for channel in ("opening", "convergence", "divergence", "shear"):
        sample = getattr(motion, channel)
        np.testing.assert_allclose(
            sample.hessians, sample.hessians.swapaxes(1, 2), atol=1e-12
        )

    dense = field.sample_with_hessian(points)
    step = 1e-5
    for name in ("convergence", "divergence", "shear"):
        hessian_sample = getattr(dense, name)
        finite_hessian = np.empty_like(hessian_sample.hessians)
        for axis in range(3):
            offset = np.zeros_like(points)
            offset[:, axis] = step
            plus = getattr(field.sample_with_gradient(points + offset), name)
            minus = getattr(field.sample_with_gradient(points - offset), name)
            finite_hessian[:, :, axis] = (plus.gradients - minus.gradients) / (
                2.0 * step
            )
        np.testing.assert_allclose(
            hessian_sample.hessians, finite_hessian, rtol=3e-5, atol=3e-7
        )


def test_zero_relative_motion_hessians_and_dense_hessian_blocks():
    seeds = [[-1, 0, 0], [1, 0, 0], [0, 2, 0]]
    _, field = _interaction(seeds, [[0, 0, 1]] * 3, width=0.5)
    point = np.array([[0.0, 0.75, 0.0]])
    motion = field.motion.sample_with_hessian(point)
    np.testing.assert_array_equal(
        motion.shear.values, np.zeros(len(motion.query_indices))
    )
    np.testing.assert_array_equal(
        motion.shear.gradients, np.zeros_like(motion.shear.gradients)
    )
    np.testing.assert_array_equal(
        motion.shear.hessians, np.zeros_like(motion.shear.hessians)
    )
    points = np.repeat(point, 1025, axis=0)
    sample = field.sample_with_hessian(points)
    for name in ("convergence", "divergence", "shear"):
        value = getattr(sample, name)
        assert value.values.shape == (len(points),)
        assert value.gradients.shape == (len(points), 3)
        assert value.hessians.shape == (len(points), 3, 3)
        assert not value.hessians.flags.writeable
    empty = field.sample_with_hessian(np.empty((0, 3)))
    assert empty.shear.hessians.shape == (0, 3, 3)
    assert not empty.shear.hessians.flags.writeable


def test_nonlinear_warp_and_region_junction_motion_hessians():
    seeds = np.array([[-1, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=float)
    warp = ShearWarpField(
        ShearWarpConfig(iterations=1, amplitude=0.3), AnalyticShear("sinusoidal")
    )
    _, field = _interaction(
        seeds,
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        width=0.5,
        warp=warp,
    )
    points = np.array([[0.08, 0.62, 0.13]])
    direct = field.motion.sample_with_hessian(points)
    assert len(direct.query_indices) >= 2
    np.testing.assert_allclose(
        direct.opening.hessians,
        direct.opening.hessians.swapaxes(1, 2),
        atol=1e-12,
    )
    dense = field.sample_with_hessian(points)
    step = 1e-5
    for axis in range(3):
        offset = np.zeros_like(points)
        offset[:, axis] = step
        plus = field.sample_with_gradient(points + offset)
        minus = field.sample_with_gradient(points - offset)
        for name in ("convergence", "divergence", "shear"):
            expected = (
                getattr(plus, name).gradients - getattr(minus, name).gradients
            ) / (2.0 * step)
            np.testing.assert_allclose(
                getattr(dense, name).hessians[:, :, axis],
                expected,
                rtol=5e-4,
                atol=3e-6,
            )
