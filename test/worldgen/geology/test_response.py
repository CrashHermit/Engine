from test.worldgen.field.shear_fixtures import AnalyticShear
import numpy as np
from test.worldgen.field.vector_fixtures import ConstantRegionVectors

from src.worldgen.geology.collision import collision_profile, collision_relief
from src.worldgen.geology.divergence import (
    continental_rift_relief,
    divergent_profile,
    oceanic_ridge_relief,
)
from src.worldgen.geology.fault import fault_profile, fault_relief
from src.worldgen.geology.subduction import subduction_profile, subduction_relief
from src.worldgen.field.boundary_motion import BoundaryMotionField
from src.worldgen.field.boundary_response import BoundaryResponseField
from src.worldgen.field.boundary_vector import BoundaryVectorField
from src.worldgen.field.compose import WarpedScalarField
from src.worldgen.field.region_influence import (
    RegionInfluenceConfig,
    RegionInfluenceField,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.field.voronoi import VoronoiField3D
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from src.worldgen.field.differential import (
    ScalarSample,
    compose_scalar_sample,
    multiply_scalar_hessian_samples,
    multiply_scalar_samples,
    scale_scalar_hessian_sample,
    scale_scalar_sample,
    sum_scalar_hessian_samples,
    sum_scalar_samples,
)
from src.worldgen.geology.fault import (
    fault_profile_with_hessian,
    fault_profile_with_partials,
)
from src.worldgen.geology.subduction import (
    subduction_profile_with_hessian,
    subduction_profile_with_partials,
)


RESPONSES = (
    collision_relief,
    continental_rift_relief,
    oceanic_ridge_relief,
    subduction_relief,
    fault_relief,
)


def test_profile_shapes_preserve_crests_trenches_and_axial_valleys():
    broad, crest = collision_profile(0.0, 4.0, 0.2)
    assert broad == 1.0
    assert crest == 1.0
    assert collision_profile(3.5, 4.0, 0.2)[1] == 0.0

    assert subduction_profile(-0.0, 4.0) == subduction_profile(0.0, 4.0)
    assert subduction_profile(-0.0, 4.0) < 0.0
    assert subduction_profile(1.0, 4.0) > 0.0
    assert subduction_profile(4.0, 4.0) == 0.0

    normal_trench = subduction_profile(-0.5, 4.0)
    deep_trench = subduction_profile(-0.5, 4.0, trench_depth_multiplier=4.0)
    np.testing.assert_allclose(deep_trench, normal_trench * 4.0)

    assert divergent_profile(0.0, 4.0, True) < 0.0
    assert divergent_profile(0.0, 4.0, False) > 0.0
    assert divergent_profile(4.0, 4.0, False) == 0.0

    assert fault_profile(0.0, 4.0) == 1.0
    assert fault_profile(4.0, 4.0) == 0.0


def test_collision_crest_and_divergent_landforms_have_distinct_shapes():
    distances = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 1.1])
    strength = np.ones(len(distances))
    collision = collision_relief(distances, strength, 1.0, 2.0)
    rift = continental_rift_relief(distances, strength, 1.0, 2.0)
    ridge = oceanic_ridge_relief(distances, strength, 1.0, 2.0)
    np.testing.assert_allclose(collision[[0, 3, 4, 5]], [6, 1, 0, 0])
    assert rift[0] == -1.3
    assert rift[2] > 0
    assert 0 < ridge[0] < ridge[1] < ridge[2]
    np.testing.assert_array_equal(rift[-2:], [0, 0])
    np.testing.assert_array_equal(ridge[-2:], [0, 0])


def test_subduction_polarity_places_arc_only_on_overriding_side():
    distances = np.array([-1.0, -0.25, 0.0, 0.25, 1.0])
    relief = subduction_relief(distances, np.ones(5), 1.0, 2.0)
    np.testing.assert_allclose(relief, [0, 0, -2, 3, 0])
    reversed_polarity = subduction_relief(-distances, np.ones(5), 1.0, 2.0)
    np.testing.assert_array_equal(reversed_polarity, relief[::-1])


def test_response_strength_scaling_zero_motion_and_compact_support():
    distances = np.array([0.0, 0.05, 0.125, 0.4, 1.0, 1.5])
    strength = np.ones(len(distances))
    for response in RESPONSES:
        relief = response(distances, strength, 1.0, 2.0)
        np.testing.assert_allclose(
            response(distances, strength * 3, 1.0, 2.0), 3 * relief
        )
        np.testing.assert_array_equal(
            response(distances, strength * 0, 1.0, 2.0), np.zeros(6)
        )
        np.testing.assert_array_equal(relief[-2:], [0, 0])
        assert response(np.empty(0), np.empty(0), 1.0, 2.0).shape == (0,)
        edge = response(np.array([1 - 1e-7]), np.ones(1), 1.0, 2.0)
        assert abs(edge[0]) < 1e-6
    np.testing.assert_allclose(
        fault_relief(distances, -strength, 1.0, 2.0),
        -fault_relief(distances, strength, 1.0, 2.0),
    )


class _ProfileMotionResponse:
    def sample(self, positions, motion):
        return motion.influence * (
            subduction_relief(motion.plane_distance, motion.convergence, 1.0, 2.0)
            + fault_relief(np.abs(motion.plane_distance), motion.shear, 1.0, 0.1)
        )

    def sample_with_gradient(self, positions, motion):
        sample = motion.sample
        if len(sample.query_indices) == 0:
            return ScalarSample(
                np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
            )
        distance = ScalarSample(sample.plane_distance, motion.plane_distance_gradients)
        convergence = ScalarSample(sample.convergence, motion.convergence_gradients)
        shear = ScalarSample(sample.shear, motion.shear_gradients)
        influence = ScalarSample(sample.influence, motion.influence_gradients)
        profile, profile_d, _, _ = np.array(
            [
                subduction_profile_with_partials(float(value), 1.0)
                for value in sample.plane_distance
            ]
        ).T
        subduction = scale_scalar_sample(
            multiply_scalar_samples(
                compose_scalar_sample(distance, profile, profile_d), convergence
            ),
            2.0,
        )
        fault_profile, fault_d, _ = np.array(
            [
                fault_profile_with_partials(abs(float(value)), 1.0)
                for value in sample.plane_distance
            ]
        ).T
        fault = scale_scalar_sample(
            multiply_scalar_samples(
                compose_scalar_sample(
                    distance,
                    fault_profile,
                    fault_d * np.sign(sample.plane_distance),
                ),
                shear,
            ),
            0.1,
        )
        return multiply_scalar_samples(
            sum_scalar_samples((subduction, fault), len(sample.query_indices)),
            influence,
        )

    def sample_with_hessian(self, positions, motion):
        sample = motion
        subduction = scale_scalar_hessian_sample(
            multiply_scalar_hessian_samples(
                subduction_profile_with_hessian(sample.plane_distance, 1.0),
                sample.convergence,
            ),
            2.0,
        )
        fault = scale_scalar_hessian_sample(
            multiply_scalar_hessian_samples(
                fault_profile_with_hessian(sample.plane_distance, 1.0),
                sample.shear,
            ),
            0.1,
        )
        return multiply_scalar_hessian_samples(
            sum_scalar_hessian_samples((subduction, fault), len(sample.query_indices)),
            sample.influence,
        )


def test_subduction_and_shear_compose_per_pair_before_scalar_warp():
    regions = RegionInfluenceField(
        VoronoiField3D(np.array([[-1.0, 0, 0], [1.0, 0, 0]])),
        RegionInfluenceConfig(1.0),
    )
    overlap = RegionOverlapField(regions)
    velocities = np.array([[0.0, 0, 0], [-1.0, 1, 0]])
    motion = BoundaryMotionField(
        BoundaryVectorField(overlap, ConstantRegionVectors(velocities))
    )
    source = BoundaryResponseField(motion, _ProfileMotionResponse())
    warp = ShearWarpField(
        ShearWarpConfig(iterations=1, amplitude=1.0),
        AnalyticShear("linear_x"),
    )
    world = WarpedScalarField(source, warp)
    positions = np.array([[-1.25, 1, 0], [-1.0, 1, 0], [-0.75, 1, 0], [0, 1, 0]])
    source_positions = warp.sample(positions)
    sample = motion.sample(source_positions)
    np.testing.assert_array_equal(sample.query_indices, [0, 1, 2])
    assert sample.influence[1] == 1.0
    assert np.any(source.sample(source_positions) != 0)
    np.testing.assert_array_equal(
        world.sample(positions), source.sample(source_positions)
    )
