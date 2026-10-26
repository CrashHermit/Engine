"""Structural contracts for continuous scalar, coordinate, and vector fields."""

from typing import Protocol

import numpy as np

from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    VectorHessianSample,
    VectorSample,
    VectorThirdDerivativeSample,
)


class ScalarField(Protocol):
    """A scalar field with demand-driven derivatives through Hessian order."""

    def sample(self, positions: np.ndarray) -> np.ndarray: ...

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample: ...

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample: ...


class ScalarResponse(Protocol):
    """A scalar response and its first two derivatives by input value."""

    def sample(self, values: np.ndarray) -> np.ndarray: ...

    def derivative(self, values: np.ndarray) -> np.ndarray: ...

    def second_derivative(self, values: np.ndarray) -> np.ndarray: ...


class CoordinateField(Protocol):
    """A coordinate mapping with derivatives through Hessian order."""

    def sample(self, positions: np.ndarray) -> np.ndarray: ...

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample: ...

    def sample_with_hessian(self, positions: np.ndarray) -> VectorHessianSample: ...


class ThirdOrderCoordinateField(CoordinateField, Protocol):
    """A coordinate mapping that also exposes third derivatives."""

    def sample_with_third_derivatives(
        self, positions: np.ndarray
    ) -> VectorThirdDerivativeSample: ...


class InvertibleCoordinateField(ThirdOrderCoordinateField, Protocol):
    """A third-order coordinate mapping with analytic inverse methods."""

    def inverse(self, positions: np.ndarray) -> np.ndarray: ...

    def inverse_with_jacobian(self, positions: np.ndarray) -> VectorSample: ...

    def inverse_with_hessian(self, positions: np.ndarray) -> VectorHessianSample: ...

    def inverse_with_third_derivatives(
        self, positions: np.ndarray
    ) -> VectorThirdDerivativeSample: ...


class VectorField(Protocol):
    """A Cartesian vector field with derivatives through Hessian order."""

    def sample(self, positions: np.ndarray) -> np.ndarray: ...

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample: ...

    def sample_with_hessian(self, positions: np.ndarray) -> VectorHessianSample: ...
