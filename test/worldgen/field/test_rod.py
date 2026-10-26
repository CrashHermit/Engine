import numpy as np
import pytest
from numba import get_num_threads, set_num_threads

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.rod import RodScalarField, rod_relief


class PolynomialScalarField:
    def __init__(self, constant=1.0, linear=(0.0, 0.0, 0.0), quadratic=None):
        self.constant = constant
        self.linear = np.asarray(linear, dtype=np.float64)
        self.quadratic = (
            np.zeros((3, 3))
            if quadratic is None
            else np.asarray(quadratic, dtype=np.float64)
        )

    def sample(self, positions):
        return (
            self.constant
            + positions @ self.linear
            + 0.5 * np.einsum("ni,ij,nj->n", positions, self.quadratic, positions)
        )

    def sample_with_gradient(self, positions):
        values = self.sample(positions)
        gradients = self.linear + positions @ self.quadratic
        return ScalarSample(values, gradients)

    def sample_with_hessian(self, positions):
        sample = self.sample_with_gradient(positions)
        hessians = np.broadcast_to(self.quadratic, (len(positions), 3, 3))
        return ScalarHessianSample(sample.values, sample.gradients, hessians)


def _constant_field(value):
    return PolynomialScalarField(constant=value)


def test_rod_relief_has_radial_support_and_smooth_axial_tapers() -> None:
    field = RodScalarField(
        directions=np.array([[0.0, 0.0, 7.0]]),
        widths=np.array([0.2]),
        lengths=np.array([2.0]),
        heights=np.array([3.0]),
        taper_fraction=0.1,
    )
    points = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.1, 0.0, 1.0],
            [0.2, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, 1.9],
        ]
    )
    values = field.sample(points)
    assert values[0] == 3.0
    assert 0.0 < values[1] < values[0]
    np.testing.assert_array_equal(values[2:6], 0.0)
    np.testing.assert_allclose(values[6:], [1.5, 1.5])

    # Position remains source-space Cartesian data; it is not projected to a sphere.
    np.testing.assert_allclose(field.sample(np.array([[0.0, 0.0, 0.5]])), [3.0])


@pytest.mark.parametrize("sampler", ["field", "helper"])
def test_default_radial_profile_has_c2_support_joins(sampler):
    field = RodScalarField(
        np.array([[0.0, 0.0, 1.0]]),
        np.array([1.0]),
        np.array([2.0]),
        np.array([1.0]),
    )

    def sample(radii):
        axial = np.ones(len(radii))
        if sampler == "field":
            return field.sample(np.column_stack((radii, np.zeros(len(radii)), axial)))
        return rod_relief(axial, radii * radii, width=1.0, length=2.0, height=1.0)

    np.testing.assert_array_equal(sample(np.array([0.0, 1.0, 1.2])), [1.0, 0.0, 0.0])
    step = 1e-5
    values = sample(1.0 + step * np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    left_curvature = (values[0] - 2.0 * values[1] + values[2]) / step**2
    right_curvature = (values[2] - 2.0 * values[3] + values[4]) / step**2
    np.testing.assert_allclose([left_curvature, right_curvature], 0.0, atol=1e-3)


def test_raw_direction_scale_does_not_change_rod_geometry() -> None:
    points = np.array([[0.04, 0.0, 1.0], [0.0, 0.0, 1.0]])
    fields = [
        RodScalarField(
            directions=np.array([[0.0, 0.0, scale]]),
            widths=np.array([0.2]),
            lengths=np.array([2.0]),
            heights=np.array([3.0]),
        )
        for scale in (0.01, 1.0, 97.0)
    ]
    for field in fields[1:]:
        np.testing.assert_array_equal(field.sample(points), fields[0].sample(points))


def test_rods_add_independently_and_zero_or_empty_samples_are_immutable() -> None:
    points = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.1, 0.1]])
    both = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        widths=np.array([0.4, 0.4]),
        lengths=np.array([2.0, 2.0]),
        heights=np.array([2.0, 5.0]),
    )
    components = [
        RodScalarField(
            directions=np.array([direction]),
            widths=np.array([0.4]),
            lengths=np.array([2.0]),
            heights=np.array([height]),
        ).sample(points)
        for direction, height in (([0.0, 0.0, 1.0], 2.0), ([0.0, 1.0, 0.0], 5.0))
    ]
    np.testing.assert_array_equal(both.sample(points), components[0] + components[1])
    assert components[0][-1] > 0 and components[1][-1] > 0

    empty_rods = RodScalarField(
        directions=np.empty((0, 3)),
        widths=np.empty(0),
        lengths=np.empty(0),
        heights=np.empty(0),
    )
    no_rods = empty_rods.sample(points)
    no_points = both.sample(np.empty((0, 3)))
    for result, shape in ((no_rods, (3,)), (no_points, (0,))):
        assert result.dtype == np.float64
        assert result.shape == shape
        assert not result.flags.writeable
        np.testing.assert_array_equal(result, np.zeros(shape, dtype=np.float64))


def test_multipliers_modulate_width_length_and_height() -> None:
    base = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0]]),
        widths=np.array([0.2]),
        lengths=np.array([2.0]),
        heights=np.array([3.0]),
    )
    width_changed = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0]]),
        widths=np.array([0.2]),
        lengths=np.array([2.0]),
        heights=np.array([3.0]),
        width_multiplier=_constant_field(2.0),
    )
    height_changed = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0]]),
        widths=np.array([0.2]),
        lengths=np.array([2.0]),
        heights=np.array([3.0]),
        height_multiplier=_constant_field(0.5),
    )
    length_changed = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0]]),
        widths=np.array([0.2]),
        lengths=np.array([2.0]),
        heights=np.array([3.0]),
        length_multiplier=_constant_field(2.0),
    )
    np.testing.assert_allclose(
        width_changed.sample([[0.2, 0.0, 1.0]]), base.sample([[0.1, 0.0, 1.0]])
    )
    np.testing.assert_allclose(height_changed.sample([[0.0, 0.0, 1.0]]), [1.5])
    np.testing.assert_allclose(base.sample([[0.0, 0.0, 3.0]]), [0.0])
    assert length_changed.sample(np.array([[0.0, 0.0, 3.0]]))[0] > 0.0


def test_polynomial_modifiers_preserve_split_and_permutation_sampling() -> None:
    width = PolynomialScalarField(linear=(0.1, 0.0, 0.0))
    length = PolynomialScalarField(linear=(0.0, 0.07, 0.0))
    height = PolynomialScalarField(linear=(0.0, 0.0, -0.05))
    field = RodScalarField(
        np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
        np.array([0.2, 0.3]),
        np.array([2.0, 2.0]),
        np.array([2.0, 3.0]),
        width_multiplier=width,
        length_multiplier=length,
        height_multiplier=height,
    )
    points = np.array([[0.01, 0.0, 1.0], [0.0, 0.01, 1.0], [0.02, 0.0, 1.2]])
    original_points = points.copy()
    expected = field.sample(points)
    split = np.concatenate([field.sample(points[:1]), field.sample(points[1:])])
    np.testing.assert_allclose(split, expected)
    reordered = field.sample(points[[2, 0, 1]])
    np.testing.assert_allclose(reordered[[1, 2, 0]], expected)
    np.testing.assert_array_equal(points, original_points)
    field.sample(np.empty((0, 3)))
    empty_rods = RodScalarField(
        np.empty((0, 3)),
        np.empty(0),
        np.empty(0),
        np.empty(0),
        width_multiplier=width,
        length_multiplier=length,
        height_multiplier=height,
    )
    empty_rods.sample(points)


def test_rod_definition_arrays_are_owned_and_read_only() -> None:
    inputs = [
        np.array([[0.0, 0.0, 3.0]]),
        np.array([0.2]),
        np.array([2.0]),
        np.array([3.0]),
    ]
    field = RodScalarField(*inputs)
    inputs[0][0, 2] = 100.0
    inputs[1][0] = 99.0
    np.testing.assert_array_equal(field.directions, [[0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(field.widths, [0.2])
    for array in (field.directions, field.widths, field.lengths, field.heights):
        assert not array.flags.writeable
        try:
            array[0] = 1.0
        except ValueError:
            pass
        else:
            raise AssertionError("rod definitions must be immutable")


@pytest.mark.parametrize("power", [0.0, 1.0, 2.0, 2.5, 3.0])
def test_rod_gradients_include_all_spatial_modifiers_and_profile_powers(power):
    width_slope = np.array([0.1, -0.04, 0.03])
    length_slope = np.array([-0.02, 0.06, 0.04])
    height_slope = np.array([0.03, 0.02, -0.05])
    field = RodScalarField(
        directions=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]),
        widths=np.array([0.4, 0.3, 0.5]),
        lengths=np.array([1.0, 1.6, 2.0]),
        heights=np.array([0.8, -0.4, 1.3]),
        taper_fraction=0.2,
        profile_power=power,
        width_multiplier=PolynomialScalarField(linear=width_slope),
        length_multiplier=PolynomialScalarField(linear=length_slope),
        height_multiplier=PolynomialScalarField(linear=height_slope),
    )
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.05, 0.06, 0.1],
            [0.1, 0.1, 0.9],
            [-0.2, 0.1, 0.4],
            [-0.3, -0.2, -0.4],
            [0.6, 0.6, 0.6],
            [2.0, 1.0, 2.0],
        ]
    )
    sampled = field.sample_with_gradient(points)
    np.testing.assert_array_equal(sampled.values, field.sample(points))
    step = 1e-6
    numerical = np.column_stack(
        [
            (
                field.sample(points + np.eye(3)[axis] * step)
                - field.sample(points - np.eye(3)[axis] * step)
            )
            / (2.0 * step)
            for axis in range(3)
        ]
    )
    np.testing.assert_allclose(sampled.gradients, numerical, rtol=2e-5, atol=2e-8)
    np.testing.assert_array_equal(sampled.gradients[0], np.zeros(3))


def test_parallel_rods_preserve_values_gradients_and_query_order():
    rng = np.random.default_rng(7316)
    field = RodScalarField(
        directions=rng.uniform(-1.0, 1.0, (48, 3)),
        widths=rng.uniform(0.1, 0.6, 48),
        lengths=rng.uniform(0.8, 2.0, 48),
        heights=rng.uniform(-1.0, 2.0, 48),
    )
    positions = rng.uniform(-1.2, 1.2, (1030, 3))[::2]
    positions.setflags(write=False)
    before = positions.copy()
    parts = [
        field.sample_with_gradient(positions[start : start + 17])
        for start in range(0, len(positions), 17)
    ]
    expected_values = np.concatenate([part.values for part in parts])
    expected_gradients = np.concatenate([part.gradients for part in parts])
    original_threads = get_num_threads()
    try:
        for count in sorted({1, min(4, original_threads)}):
            set_num_threads(count)
            for _ in range(2):
                values = field.sample(positions)
                sample = field.sample_with_gradient(positions)
                np.testing.assert_array_equal(values, expected_values)
                np.testing.assert_array_equal(sample.values, expected_values)
                np.testing.assert_array_equal(sample.gradients, expected_gradients)
                assert not values.flags.writeable
                assert not sample.values.flags.writeable
                assert not sample.gradients.flags.writeable
    finally:
        set_num_threads(original_threads)
    permutation = rng.permutation(len(positions))
    reordered = field.sample_with_gradient(positions[permutation])
    np.testing.assert_array_equal(reordered.values, expected_values[permutation])
    np.testing.assert_array_equal(reordered.gradients, expected_gradients[permutation])
    np.testing.assert_array_equal(positions, before)


def test_empty_rod_gradient_queries_return_typed_immutable_zeros():
    field = RodScalarField(np.empty((0, 3)), np.empty(0), np.empty(0), np.empty(0))
    for positions in (np.empty((0, 3)), np.array([[0.1, -0.2, 0.3]])):
        result = field.sample_with_gradient(positions)
        np.testing.assert_array_equal(result.values, np.zeros(len(positions)))
        np.testing.assert_array_equal(result.gradients, np.zeros((len(positions), 3)))
        assert result.values.dtype == np.float64
        assert result.gradients.dtype == np.float64
        assert not result.values.flags.writeable
        assert not result.gradients.flags.writeable
