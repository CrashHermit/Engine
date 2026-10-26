import numpy as np
from src.worldgen.field.differential import ScalarHessianSample
from src.worldgen.utilities.curves import saturating_response_second_derivative
from src.worldgen.geology.divergence import (
    divergent_profile_with_hessian,
    divergent_responses_with_hessian,
    ridge_flank_weight_with_hessian,
)
from src.worldgen.geology.fault import (
    fault_profile_with_hessian,
    fault_responses_with_hessian,
)


def _sample(values, gradients=None, hessians=None):
    values = np.asarray(values, dtype=np.float64)
    count = len(values)
    if gradients is None:
        gradients = np.zeros((count, 3), dtype=np.float64)
    if hessians is None:
        hessians = np.zeros((count, 3, 3), dtype=np.float64)
    return ScalarHessianSample(values, gradients, hessians)


def test_rift_shoulder_curvature_is_preserved_at_signed_distance_zero():
    width = 2.3
    shoulder_height = 0.42
    distance = _sample([0.0], np.array([[1.0, 0.0, 0.0]]))
    profile = divergent_profile_with_hessian(
        distance, width, True, shoulder_height_multiplier=shoulder_height
    )
    assert profile.gradients[0, 0] == 0.0
    np.testing.assert_allclose(
        profile.hessians[0, 0, 0], 32.0 * shoulder_height / width**2
    )


def test_divergent_profiles_have_c2_support_and_detail_off_matches_base():
    width = 2.0
    support = _sample([width], np.array([[1.0, 0.0, 0.0]]))
    profile = divergent_profile_with_hessian(support, width, True)
    np.testing.assert_array_equal(profile.values, [0.0])
    np.testing.assert_array_equal(profile.gradients, np.zeros((1, 3)))
    np.testing.assert_array_equal(profile.hessians, np.zeros((1, 3, 3)))

    plane = _sample([0.4, 0.8], np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    motion = _sample([0.7, -0.2], np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
    plain = divergent_responses_with_hessian(
        plane,
        motion,
        rift_parameters=(2.0, 0.8),
        ridge_parameters=(2.4, 1.1, 0.25),
        response_scale=0.5,
    )
    zero_detail = _sample([0.5, 0.5])
    detailed = divergent_responses_with_hessian(
        plane,
        motion,
        rift_parameters=(2.0, 0.8),
        ridge_parameters=(2.4, 1.1, 0.25),
        response_scale=0.5,
        detail_weights=zero_detail,
        rift_strength=0.0,
        ridge_strength=0.0,
    )
    for expected, actual in zip(plain, detailed, strict=True):
        np.testing.assert_allclose(actual.values, expected.values)
        np.testing.assert_allclose(actual.gradients, expected.gradients)
        np.testing.assert_allclose(actual.hessians, expected.hessians)


def test_fault_profile_and_ridge_flank_support_joins_are_c2():
    points = _sample(
        [1.0, -1.0],
        np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    fault = fault_profile_with_hessian(points, 1.0)
    np.testing.assert_array_equal(fault.values, [0.0, 0.0])
    np.testing.assert_array_equal(fault.gradients, np.zeros((2, 3)))
    np.testing.assert_array_equal(fault.hessians, np.zeros((2, 3, 3)))

    flank = ridge_flank_weight_with_hessian(
        _sample(
            [1.0, 2.0],
            np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        ),
        axial_width=1.0,
    )
    np.testing.assert_array_equal(flank.values, [0.0, 1.0])
    np.testing.assert_array_equal(flank.gradients, np.zeros((2, 3)))
    np.testing.assert_array_equal(flank.hessians, np.zeros((2, 3, 3)))


def test_fault_strength_hessians_include_motion_and_detail_mixed_partials():
    closing = _sample(
        [0.3],
        np.array([[0.4, 0.0, 0.0]]),
        np.array([[[0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
    )
    shear = _sample(
        [0.7],
        np.array([[0.0, 0.5, 0.0]]),
        np.array([[[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0]]]),
    )
    distance = _sample([0.2], np.array([[0.0, 0.0, 1.0]]))
    detail = _sample([0.6], np.array([[0.0, 0.2, 0.0]]))
    transformed, sheared = fault_responses_with_hessian(
        distance,
        closing,
        shear,
        transform_parameters=(1.0, 0.8, 0.25),
        shear_parameters=(1.2, 1.1, 0.4),
        smoothing=0.3,
        response_scale=0.6,
        detail_weights=detail,
    )
    assert transformed.hessians[0, 0, 1] != 0.0
    assert sheared.hessians[0, 0, 1] != 0.0

    zero_motion = _sample([0.0], np.zeros((1, 3)), np.zeros((1, 3, 3)))
    zero_transform, zero_shear = fault_responses_with_hessian(
        distance,
        zero_motion,
        zero_motion,
        transform_parameters=(1.0, 0.8, 0.25),
        shear_parameters=(1.2, 1.1, 0.4),
        smoothing=0.3,
        response_scale=0.6,
    )
    np.testing.assert_array_equal(zero_transform.values, [0.0])
    np.testing.assert_array_equal(zero_shear.values, [0.0])
    assert np.all(np.isfinite(zero_transform.hessians))
    assert np.all(np.isfinite(zero_shear.hessians))


def test_saturating_response_curvature_matches_closed_form():
    values = np.array([-1.3, 0.0, 0.8])
    scale = 0.6
    expected = -3.0 * scale**2 * values / (values * values + scale**2) ** 2.5
    np.testing.assert_allclose(
        saturating_response_second_derivative(values, scale), expected
    )
