"""Cartesian differential sampling contracts shared by continuous fields."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ScalarSample:
    """Scalar values (N,) and input-coordinate gradients (N, 3)."""

    values: np.ndarray
    gradients: np.ndarray

    def __post_init__(self) -> None:
        self.values.setflags(write=False)
        self.gradients.setflags(write=False)


@dataclass(frozen=True, slots=True)
class VectorSample:
    """Vectors/coordinates (N, 3) and Jacobians (N, output_axis, input_axis)."""

    values: np.ndarray
    jacobians: np.ndarray

    def __post_init__(self) -> None:
        self.values.setflags(write=False)
        self.jacobians.setflags(write=False)


@dataclass(frozen=True, slots=True)
class ScalarHessianSample:
    """Scalar values, gradients, and Hessians (query, input_axis, input_axis)."""

    values: np.ndarray
    gradients: np.ndarray
    hessians: np.ndarray

    def __post_init__(self) -> None:
        self.values.setflags(write=False)
        self.gradients.setflags(write=False)
        self.hessians.setflags(write=False)


@dataclass(frozen=True, slots=True)
class VectorHessianSample:
    """Map values, Jacobians, and Hessians (query, output_axis, input, input)."""

    values: np.ndarray
    jacobians: np.ndarray
    hessians: np.ndarray

    def __post_init__(self) -> None:
        self.values.setflags(write=False)
        self.jacobians.setflags(write=False)
        self.hessians.setflags(write=False)


@dataclass(frozen=True, slots=True)
class ScalarThirdDerivativeSample:
    """Scalar values through third derivatives, aligned by query."""

    values: np.ndarray
    gradients: np.ndarray
    hessians: np.ndarray
    third_derivatives: np.ndarray

    def __post_init__(self) -> None:
        self.values.setflags(write=False)
        self.gradients.setflags(write=False)
        self.hessians.setflags(write=False)
        self.third_derivatives.setflags(write=False)


@dataclass(frozen=True, slots=True)
class VectorThirdDerivativeSample:
    """Vector map derivatives through order three, aligned by query/output."""

    values: np.ndarray
    jacobians: np.ndarray
    hessians: np.ndarray
    third_derivatives: np.ndarray

    def __post_init__(self) -> None:
        self.values.setflags(write=False)
        self.jacobians.setflags(write=False)
        self.hessians.setflags(write=False)
        self.third_derivatives.setflags(write=False)


def scale_scalar_sample(sample: ScalarSample, factor: float) -> ScalarSample:
    """Scale scalar values and gradients by one constant."""
    return ScalarSample(sample.values * factor, sample.gradients * factor)


def scale_scalar_hessian_sample(
    sample: ScalarHessianSample, factor: float
) -> ScalarHessianSample:
    """Scale a scalar field through second order by one constant."""
    return ScalarHessianSample(
        sample.values * factor,
        sample.gradients * factor,
        sample.hessians * factor,
    )


def sum_scalar_samples(
    samples: tuple[ScalarSample, ...], query_count: int
) -> ScalarSample:
    """Sum scalar value/gradient samples left-to-right."""
    values = np.zeros(query_count, dtype=np.float64)
    gradients = np.zeros((query_count, 3), dtype=np.float64)
    for sample in samples:
        values += sample.values
        gradients += sample.gradients
    return ScalarSample(values, gradients)


def sum_scalar_hessian_samples(
    samples: tuple[ScalarHessianSample, ...], query_count: int
) -> ScalarHessianSample:
    """Sum scalar samples through Hessian order left-to-right."""
    values = np.zeros(query_count, dtype=np.float64)
    gradients = np.zeros((query_count, 3), dtype=np.float64)
    hessians = np.zeros((query_count, 3, 3), dtype=np.float64)
    for sample in samples:
        values += sample.values
        gradients += sample.gradients
        hessians += sample.hessians
    return ScalarHessianSample(values, gradients, hessians)


def multiply_scalar_samples(left: ScalarSample, right: ScalarSample) -> ScalarSample:
    """Apply the scalar product rule through first order."""
    return ScalarSample(
        left.values * right.values,
        left.gradients * right.values[:, None] + right.gradients * left.values[:, None],
    )


def compose_scalar_sample(
    sample: ScalarSample, values: np.ndarray, first: np.ndarray
) -> ScalarSample:
    """Apply a scalar response's first derivative by the chain rule."""
    return ScalarSample(values, first[:, None] * sample.gradients)


def positive_power_scalar_hessian_sample(
    sample: ScalarHessianSample, power: float
) -> ScalarHessianSample:
    """Apply a power response to a strictly positive scalar field."""
    values = sample.values**power
    first = power * sample.values ** (power - 1.0)
    second = power * (power - 1.0) * sample.values ** (power - 2.0)
    return compose_scalar_hessian_sample(sample, values, first, second)


def sum_indexed_scalar_values(
    query_indices: np.ndarray, values: np.ndarray, query_count: int
) -> np.ndarray:
    """Reduce sparse scalar values into their query rows."""
    result = np.asarray(
        np.bincount(query_indices, weights=values, minlength=query_count),
        dtype=np.float64,
    )
    result.setflags(write=False)
    return result


def sum_indexed_scalar_hessian_samples(
    query_indices: np.ndarray, sample: ScalarHessianSample, query_count: int
) -> ScalarHessianSample:
    """Reduce sparse scalar contributions through Hessian order."""
    value_sample = sum_indexed_scalar_samples(
        query_indices, ScalarSample(sample.values, sample.gradients), query_count
    )
    hessians = np.empty((query_count, 3, 3), dtype=np.float64)
    for first_axis in range(3):
        for second_axis in range(3):
            hessians[:, first_axis, second_axis] = np.bincount(
                query_indices,
                weights=sample.hessians[:, first_axis, second_axis],
                minlength=query_count,
            )
    return ScalarHessianSample(value_sample.values, value_sample.gradients, hessians)


def multiply_scalar_hessian_samples(
    left: ScalarHessianSample, right: ScalarHessianSample
) -> ScalarHessianSample:
    """Apply the scalar product rule through second order."""
    cross = left.gradients[:, :, None] * right.gradients[:, None, :]
    return ScalarHessianSample(
        left.values * right.values,
        left.gradients * right.values[:, None] + right.gradients * left.values[:, None],
        left.hessians * right.values[:, None, None]
        + right.hessians * left.values[:, None, None]
        + cross
        + np.swapaxes(cross, -1, -2),
    )


def compose_scalar_hessian_sample(
    sample: ScalarHessianSample,
    values: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> ScalarHessianSample:
    """Apply a scalar response's input derivatives by the chain rule."""
    return ScalarHessianSample(
        values,
        first[:, None] * sample.gradients,
        first[:, None, None] * sample.hessians
        + second[:, None, None]
        * sample.gradients[:, :, None]
        * sample.gradients[:, None, :],
    )


def sum_indexed_scalar_samples(
    query_indices: np.ndarray, sample: ScalarSample, query_count: int
) -> ScalarSample:
    """Reduce sparse scalar contributions and gradients into their query rows."""
    values = sum_indexed_scalar_values(query_indices, sample.values, query_count)
    gradients = np.empty((query_count, 3), dtype=np.float64)
    for axis in range(3):
        gradients[:, axis] = np.bincount(
            query_indices, weights=sample.gradients[:, axis], minlength=query_count
        )
    return ScalarSample(values, gradients)
