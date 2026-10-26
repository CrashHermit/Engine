import numpy as np
import pytest
from numba import njit

from src.worldgen.utilities.curves import (
    saturating_response,
    saturating_response_derivative,
    smooth_upper_bound,
    smooth_upper_bound_derivative,
    smooth_upper_bound_second_derivative,
    smoothstep,
    smoothstep_scalar,
    smoothstep_derivative,
    smoothstep_derivative_scalar,
    smoothstep_second_derivative,
    smoothstep_second_derivative_scalar,
)


@pytest.fixture(params=["array", "scalar"])
def transition(request):
    if request.param == "array":
        return smoothstep, smoothstep_derivative, smoothstep_second_derivative
    functions = (
        smoothstep_scalar,
        smoothstep_derivative_scalar,
        smoothstep_second_derivative_scalar,
    )
    return tuple(
        lambda values, function=njit(function): np.fromiter(
            (function(value) for value in values), dtype=np.float64
        )
        for function in functions
    )


def test_smoothstep_is_bounded_monotone_and_complementary(transition):
    sample, _, _ = transition
    parameters = np.linspace(-1.0, 2.0, 301)
    values = sample(parameters)

    np.testing.assert_array_equal(values[parameters <= 0.0], 0.0)
    np.testing.assert_array_equal(values[parameters >= 1.0], 1.0)
    np.testing.assert_array_equal(sample(np.array([0.0, 0.5, 1.0])), [0.0, 0.5, 1.0])
    assert np.all((values >= 0.0) & (values <= 1.0))
    assert np.all(np.diff(values) >= 0.0)
    np.testing.assert_allclose(values + sample(1.0 - parameters), 1.0, atol=3e-15)


def test_smoothstep_derivatives_match_values_and_gradients(transition):
    sample, first, second = transition
    parameters = np.array([-0.2, 0.13, 0.37, 0.5, 0.73, 0.88, 1.2])
    step = 1e-5
    numerical_first = (sample(parameters + step) - sample(parameters - step)) / (
        2 * step
    )
    numerical_second = (first(parameters + step) - first(parameters - step)) / (
        2 * step
    )

    np.testing.assert_allclose(first(parameters), numerical_first, rtol=5e-7, atol=1e-8)
    np.testing.assert_allclose(
        second(parameters), numerical_second, rtol=5e-7, atol=1e-8
    )


def test_smoothstep_support_joins_have_zero_slope_and_curvature(transition):
    _, first, second = transition
    endpoints_and_exterior = np.array([-1.0, 0.0, 1.0, 2.0])
    np.testing.assert_array_equal(first(endpoints_and_exterior), 0.0)
    np.testing.assert_array_equal(second(endpoints_and_exterior), 0.0)
    step = 1e-5
    for join in (0.0, 1.0):
        parameters = np.array([join - step, join, join + step])
        one_sided_curvatures = np.diff(first(parameters)) / step
        np.testing.assert_allclose(one_sided_curvatures, 0.0, atol=4e-4)


def test_smooth_upper_bound_preserves_weak_values_and_exact_ceiling():
    values = np.array([-2.0, 0.0, 0.1, 0.8, 0.9, 1.0, 1.1, 3.0])
    bounded = smooth_upper_bound(values, upper=1.0, transition_half_width=0.1)
    np.testing.assert_array_equal(bounded[:5], values[:5])
    np.testing.assert_array_equal(bounded[-2:], [1.0, 1.0])
    assert 0.9 < bounded[5] < 1.0
    assert np.all(np.diff(bounded) >= 0.0)
    assert np.all(bounded <= 1.0)
    assert np.all(bounded <= values)


@pytest.mark.parametrize("join, expected_slope", [(0.9, 1.0), (1.1, 0.0)])
def test_smooth_upper_bound_has_c2_joins(join, expected_slope):
    step = 1e-6
    coordinates = np.array([join - step, join, join + step])
    values = smooth_upper_bound(
        coordinates,
        upper=1.0,
        transition_half_width=0.1,
    )
    np.testing.assert_allclose(np.diff(values) / step, expected_slope, atol=1e-5)
    slopes = smooth_upper_bound_derivative(
        coordinates, upper=1.0, transition_half_width=0.1
    )
    curvatures = smooth_upper_bound_second_derivative(
        coordinates, upper=1.0, transition_half_width=0.1
    )
    np.testing.assert_allclose(slopes[1], expected_slope, atol=1e-14)
    np.testing.assert_allclose(curvatures[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(np.diff(slopes) / step, 0.0, atol=1e-4)


@pytest.mark.parametrize("upper, half_width", [(1.0, 0.1), (2.3, 0.17)])
def test_smooth_upper_bound_derivatives_follow_input_scale(upper, half_width):
    coordinates = (
        upper - half_width + 2 * half_width * np.array([-0.5, 0.15, 0.5, 0.85, 1.5])
    )
    settings = dict(upper=upper, transition_half_width=half_width)
    step = half_width * 1e-5
    numerical_first = (
        smooth_upper_bound(coordinates + step, **settings)
        - smooth_upper_bound(coordinates - step, **settings)
    ) / (2 * step)
    numerical_second = (
        smooth_upper_bound_derivative(coordinates + step, **settings)
        - smooth_upper_bound_derivative(coordinates - step, **settings)
    ) / (2 * step)
    first = smooth_upper_bound_derivative(coordinates, **settings)
    second = smooth_upper_bound_second_derivative(coordinates, **settings)

    np.testing.assert_allclose(first, numerical_first, rtol=2e-6, atol=1e-8)
    np.testing.assert_allclose(second, numerical_second, rtol=2e-6, atol=1e-8)
    np.testing.assert_array_equal(first[[0, -1]], [1.0, 0.0])
    np.testing.assert_array_equal(second[[0, -1]], 0.0)
    np.testing.assert_array_equal(
        smooth_upper_bound(coordinates[-1:], **settings), upper
    )
    assert np.all((first >= 0.0) & (first <= 1.0))
    assert np.all(second <= 0.0)


def test_saturating_response_preserves_zero_sign_and_weak_motion():
    values = np.array([-1e-7, 0.0, 1e-7, -0.5, 0.5])
    scale = 2.0
    response = saturating_response(values, scale=scale)

    assert response[1] == 0.0
    np.testing.assert_array_equal(np.sign(response), np.sign(values))
    np.testing.assert_allclose(response[:3], values[:3] / scale, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(response[3:], values[3:] / np.hypot(values[3:], scale))


def test_saturating_response_has_bounded_strong_limit_and_sublinear_growth():
    values = np.array([1.0, 10.0, 1e6])
    scale = 0.5
    response = saturating_response(values, scale=scale)

    assert np.all((response >= 0.0) & (response < 1.0))
    assert response[2] > 0.999999
    assert response[1] - response[0] < values[1] - values[0]
    assert response[2] - response[1] < response[1] - response[0]
    np.testing.assert_allclose(response[-1], values[-1] / np.hypot(values[-1], scale))


def test_saturating_response_derivative_matches_analytic_curve():
    values = np.array([-8.0, -0.25, 0.0, 0.25, 8.0])
    scale = 1.5
    derivative = saturating_response_derivative(values, scale=scale)
    expected = scale**2 / np.hypot(values, scale) ** 3
    step = 1e-6
    numerical = (
        saturating_response(values + step, scale=scale)
        - saturating_response(values - step, scale=scale)
    ) / (2 * step)

    np.testing.assert_allclose(derivative, expected)
    np.testing.assert_allclose(derivative, numerical, rtol=2e-6, atol=1e-10)
    assert derivative[2] == 1.0 / scale
