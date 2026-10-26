import numpy as np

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
from src.worldgen.geology.collision import (
    collision_profile,
    collision_profile_with_hessian,
    collision_profile_with_partials,
)
from src.worldgen.geology.divergence import (
    divergent_profile,
    divergent_profile_with_hessian,
    divergent_profile_with_partials,
)
from src.worldgen.geology.fault import (
    fault_profile,
    fault_profile_with_hessian,
    fault_profile_with_partials,
)
from src.worldgen.field.boundary_motion import BoundaryMotionField
from src.worldgen.field.boundary_response import BoundaryResponseField
from src.worldgen.field.boundary_vector import BoundaryVectorField
from src.worldgen.field.compose import WarpedScalarField
from src.worldgen.field.motion import RegionRotationField
from src.worldgen.field.region_influence import (
    RegionInfluenceConfig,
    RegionInfluenceField,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.field.voronoi import VoronoiField3D
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField
from test.worldgen.field.shear_fixtures import AnalyticShear


class _ProfileMotionResponse:
    def sample(self, positions, motion):
        values = np.empty(len(motion.query_indices), dtype=np.float64)
        for index, distance in enumerate(motion.plane_distance):
            broad, crest = collision_profile(abs(float(distance)), 0.5, 0.2)
            divergent = divergent_profile(abs(float(distance)), 0.5, continental=True)
            fault = fault_profile(abs(float(distance)), 0.5)
            values[index] = motion.influence[index] * (
                motion.convergence[index] * (0.65 * broad + 0.35 * crest)
                + motion.divergence[index] * divergent
                + 0.15 * motion.shear[index] * fault
            )
        return values

    def sample_with_gradient(self, positions, motion):
        sample = motion.sample
        count = len(sample.query_indices)
        if count == 0:
            return ScalarSample(
                np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
            )
        distance = ScalarSample(sample.plane_distance, motion.plane_distance_gradients)
        signs = np.sign(sample.plane_distance)
        magnitudes = np.abs(sample.plane_distance)
        collision = np.asarray(
            [
                collision_profile_with_partials(float(value), 0.5, 0.2)
                for value in magnitudes
            ]
        )
        broad = compose_scalar_sample(
            distance, collision[:, 0], collision[:, 2] * signs
        )
        crest = compose_scalar_sample(
            distance, collision[:, 1], collision[:, 3] * signs
        )
        divergent_partials = np.asarray(
            [
                divergent_profile_with_partials(float(value), 0.5, continental=True)
                for value in magnitudes
            ]
        )
        divergent = compose_scalar_sample(
            distance, divergent_partials[:, 0], divergent_partials[:, 1] * signs
        )
        fault_partials = np.asarray(
            [fault_profile_with_partials(float(value), 0.5) for value in magnitudes]
        )
        fault = compose_scalar_sample(
            distance, fault_partials[:, 0], fault_partials[:, 1] * signs
        )
        convergence = ScalarSample(sample.convergence, motion.convergence_gradients)
        divergence = ScalarSample(sample.divergence, motion.divergence_gradients)
        shear = ScalarSample(sample.shear, motion.shear_gradients)
        influence = ScalarSample(sample.influence, motion.influence_gradients)
        collision_shape = sum_scalar_samples(
            (
                scale_scalar_sample(broad, 0.65),
                scale_scalar_sample(crest, 0.35),
            ),
            count,
        )
        response = sum_scalar_samples(
            (
                multiply_scalar_samples(convergence, collision_shape),
                multiply_scalar_samples(divergence, divergent),
                scale_scalar_sample(multiply_scalar_samples(shear, fault), 0.15),
            ),
            count,
        )
        return multiply_scalar_samples(response, influence)

    def sample_with_hessian(self, positions, motion):
        count = len(motion.query_indices)
        broad, crest = collision_profile_with_hessian(motion.plane_distance, 0.5, 0.2)
        divergent = divergent_profile_with_hessian(
            motion.plane_distance, 0.5, continental=True
        )
        fault = fault_profile_with_hessian(motion.plane_distance, 0.5)
        collision_shape = sum_scalar_hessian_samples(
            (
                scale_scalar_hessian_sample(broad, 0.65),
                scale_scalar_hessian_sample(crest, 0.35),
            ),
            count,
        )
        response = sum_scalar_hessian_samples(
            (
                multiply_scalar_hessian_samples(motion.convergence, collision_shape),
                multiply_scalar_hessian_samples(motion.divergence, divergent),
                scale_scalar_hessian_sample(
                    multiply_scalar_hessian_samples(motion.shear, fault), 0.15
                ),
            ),
            count,
        )
        return multiply_scalar_hessian_samples(response, motion.influence)


def _composition():
    partition = VoronoiField3D(np.array([[-1.0, 0, 0], [1.0, 0, 0]]))
    regions = RegionInfluenceField(partition, RegionInfluenceConfig(0.5))
    overlap = RegionOverlapField(regions)
    rotations = RegionRotationField(partition, np.array([[0.0, 0, 1], [0.0, 0, 2]]))
    motion = BoundaryMotionField(BoundaryVectorField(overlap, rotations))

    return regions, BoundaryResponseField(motion, _ProfileMotionResponse())


def test_pair_response_decays_smoothly_to_zero_at_overlap_support():
    _, source = _composition()
    points = np.array(
        [[0.0, 1, 0], [-0.25, 1, 0], [0.25, 1, 0], [-0.5, 1, 0], [0.5, 1, 0]]
    )
    values = source.sample(points)
    assert values[0] > values[1] == values[2] > values[3] == values[4] == 0.0
    step = 1e-5
    join_points = np.array([[0.5 - step, 1, 0], [0.5, 1, 0], [0.5 + step, 1, 0]])
    slopes = np.diff(source.sample(join_points)) / step
    np.testing.assert_allclose(slopes, 0.0, atol=1e-4)
    assert not values.flags.writeable


def test_source_and_warped_empty_and_block_sampling():
    warp = ShearWarpField(
        ShearWarpConfig(iterations=1, amplitude=1),
        AnalyticShear("linear_x"),
    )
    regions, source = _composition()
    final = WarpedScalarField(source, warp)
    points = np.random.default_rng(812).uniform(-1, 1, (1307, 3))
    full = final.sample(points)
    split = np.concatenate(
        [final.sample(points[i : i + 97]) for i in range(0, len(points), 97)]
    )
    np.testing.assert_array_equal(full, split)
    np.testing.assert_array_equal(final.sample(np.empty((0, 3))), np.empty(0))


def test_sparse_pair_response_hessian_differentiates_the_reduced_field():
    _, source = _composition()
    points = np.array([[0.13, 0.7, 0.2], [-0.22, -0.4, 0.17]])
    actual = source.sample_with_hessian(points)
    step = 1e-5
    numerical = np.stack(
        [
            (
                source.sample_with_gradient(points + step * axis).gradients
                - source.sample_with_gradient(points - step * axis).gradients
            )
            / (2.0 * step)
            for axis in np.eye(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(actual.hessians, numerical, rtol=3e-5, atol=3e-7)
    np.testing.assert_allclose(
        actual.values, source.sample(points), rtol=1e-11, atol=1e-12
    )
