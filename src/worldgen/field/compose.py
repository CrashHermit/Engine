"""Generic composition of world-coordinate transforms and scalar fields."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    VectorHessianSample,
    VectorSample,
    VectorThirdDerivativeSample,
    compose_scalar_hessian_sample,
    compose_scalar_sample,
    multiply_scalar_hessian_samples,
    multiply_scalar_samples,
    scale_scalar_hessian_sample,
    scale_scalar_sample,
    sum_scalar_hessian_samples,
    sum_scalar_samples,
)
from src.worldgen.field.protocols import (
    CoordinateField,
    InvertibleCoordinateField,
    ScalarField,
    ScalarResponse,
    ThirdOrderCoordinateField,
    VectorField,
)
from src.worldgen.geometry.differential import (
    pullback_covectors,
    pullback_normals,
    pullback_scalar_hessians,
    pullback_vectors,
    pushforward_vector_hessians,
    pushforward_vector_jacobians,
    pushforward_vectors,
)


@dataclass(frozen=True, slots=True)
class InverseCoordinateField:
    """Expose an invertible mapping's analytic inverse as a coordinate field."""

    mapping: InvertibleCoordinateField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.mapping.inverse(positions)

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample:
        return self.mapping.inverse_with_jacobian(positions)

    def sample_with_hessian(self, positions: np.ndarray) -> VectorHessianSample:
        return self.mapping.inverse_with_hessian(positions)

    def sample_with_third_derivatives(
        self, positions: np.ndarray
    ) -> VectorThirdDerivativeSample:
        return self.mapping.inverse_with_third_derivatives(positions)


@dataclass(frozen=True, slots=True)
class ConstantScalarField:
    """A spatially constant scalar field."""

    value: float

    def sample(self, positions: np.ndarray) -> np.ndarray:
        values = np.full(len(positions), self.value, dtype=np.float64)
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        count = len(positions)
        return ScalarSample(
            np.full(count, self.value, dtype=np.float64),
            np.zeros((count, 3), dtype=np.float64),
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        count = len(positions)
        return ScalarHessianSample(
            np.full(count, self.value, dtype=np.float64),
            np.zeros((count, 3), dtype=np.float64),
            np.zeros((count, 3, 3), dtype=np.float64),
        )


@dataclass(frozen=True, slots=True)
class ScaleScalarField:
    """Scale a scalar field by a constant."""

    source: ScalarField
    factor: float

    def sample(self, positions: np.ndarray) -> np.ndarray:
        values = self.source.sample(positions) * self.factor
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return scale_scalar_sample(
            self.source.sample_with_gradient(positions), self.factor
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return scale_scalar_hessian_sample(
            self.source.sample_with_hessian(positions), self.factor
        )


@dataclass(frozen=True, slots=True)
class ProductScalarField:
    """Multiply two scalar fields."""

    left: ScalarField
    right: ScalarField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        values = self.left.sample(positions) * self.right.sample(positions)
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return multiply_scalar_samples(
            self.left.sample_with_gradient(positions),
            self.right.sample_with_gradient(positions),
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return multiply_scalar_hessian_samples(
            self.left.sample_with_hessian(positions),
            self.right.sample_with_hessian(positions),
        )


@dataclass(frozen=True, slots=True)
class ResponseScalarField:
    """Apply a configured scalar response to a source field."""

    source: ScalarField
    response: ScalarResponse

    def sample(self, positions: np.ndarray) -> np.ndarray:
        values = self.response.sample(self.source.sample(positions))
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        sample = self.source.sample_with_gradient(positions)
        return compose_scalar_sample(
            sample,
            self.response.sample(sample.values),
            self.response.derivative(sample.values),
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        sample = self.source.sample_with_hessian(positions)
        return compose_scalar_hessian_sample(
            sample,
            self.response.sample(sample.values),
            self.response.derivative(sample.values),
            self.response.second_derivative(sample.values),
        )


@dataclass(frozen=True, slots=True)
class WarpedScalarField:
    """Sample a scalar source field after transforming its query coordinates."""

    source: ScalarField
    transform: CoordinateField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Evaluate only values from the source and coordinate mapping."""
        values = self.source.sample(self.transform.sample(positions))
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Pull a source gradient back with the coordinate-map Jacobian."""
        transformed = self.transform.sample_with_jacobian(positions)
        source = self.source.sample_with_gradient(transformed.values)
        return ScalarSample(
            source.values, pullback_covectors(source.gradients, transformed.jacobians)
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        """Pull the full source Hessian back through map curvature."""
        transformed = self.transform.sample_with_hessian(positions)
        source = self.source.sample_with_hessian(transformed.values)
        return ScalarHessianSample(
            source.values,
            pullback_covectors(source.gradients, transformed.jacobians),
            pullback_scalar_hessians(
                source.gradients,
                source.hessians,
                transformed.jacobians,
                transformed.hessians,
            ),
        )


@dataclass(frozen=True, slots=True)
class SumScalarField:
    """Add scalar fields in the same query coordinate system."""

    fields: tuple[ScalarField, ...]

    def sample(self, positions: np.ndarray) -> np.ndarray:
        query_points = np.asarray(positions, dtype=np.float64)
        if not self.fields:
            values = np.zeros(len(query_points), dtype=np.float64)
            values.setflags(write=False)
            return values
        values = self.fields[0].sample(query_points).copy()
        for field in self.fields[1:]:
            values += field.sample(query_points)
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        query_points = np.asarray(positions, dtype=np.float64)
        return sum_scalar_samples(
            tuple(field.sample_with_gradient(query_points) for field in self.fields),
            len(query_points),
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        query_points = np.asarray(positions, dtype=np.float64)
        return sum_scalar_hessian_samples(
            tuple(field.sample_with_hessian(query_points) for field in self.fields),
            len(query_points),
        )


@dataclass(frozen=True, slots=True)
class WarpedVectorField:
    """Transport source tangent vectors through an inverse coordinate map.

    The supplied transform maps query coordinates to source coordinates.
    Only transported values are requested here; their spatial Jacobians would
    also require second derivatives of the coordinate transform.
    """

    transform: CoordinateField
    source: VectorField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        transformed = self.transform.sample_with_jacobian(
            np.asarray(positions, dtype=np.float64)
        )
        return pullback_vectors(
            self.source.sample(transformed.values), transformed.jacobians
        )


@dataclass(frozen=True, slots=True)
class WarpedNormalField:
    """Pull back source normals with J transpose and restore unit length."""

    transform: CoordinateField
    source: VectorField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        transformed = self.transform.sample_with_jacobian(
            np.asarray(positions, dtype=np.float64)
        )
        return pullback_normals(
            self.source.sample(transformed.values), transformed.jacobians
        )


@dataclass(frozen=True, slots=True)
class PushforwardVectorField:
    """Push vector components forward while keeping source query coordinates."""

    mapping: ThirdOrderCoordinateField
    source: VectorField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        query_points = np.asarray(positions, dtype=np.float64)
        transformed = self.mapping.sample_with_jacobian(query_points)
        return pushforward_vectors(
            self.source.sample(query_points), transformed.jacobians
        )

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample:
        query_points = np.asarray(positions, dtype=np.float64)
        transformed = self.mapping.sample_with_hessian(query_points)
        source = self.source.sample_with_jacobian(query_points)
        jacobians = pushforward_vector_jacobians(
            source.values,
            source.jacobians,
            transformed.jacobians,
            transformed.hessians,
        )
        return VectorSample(
            pushforward_vectors(source.values, transformed.jacobians), jacobians
        )

    def sample_with_hessian(self, positions: np.ndarray) -> VectorHessianSample:
        query_points = np.asarray(positions, dtype=np.float64)
        transformed = self.mapping.sample_with_third_derivatives(query_points)
        source = self.source.sample_with_hessian(query_points)
        values = pushforward_vectors(source.values, transformed.jacobians)
        jacobians = pushforward_vector_jacobians(
            source.values,
            source.jacobians,
            transformed.jacobians,
            transformed.hessians,
        )
        hessians = pushforward_vector_hessians(
            source.values,
            source.jacobians,
            source.hessians,
            transformed.jacobians,
            transformed.hessians,
            transformed.third_derivatives,
        )
        return VectorHessianSample(values, jacobians, hessians)


@dataclass(frozen=True, slots=True)
class ReparameterizedVectorField:
    """Compose vector coordinates without transporting vector components."""

    transform: CoordinateField
    source: VectorField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.source.sample(
            self.transform.sample(np.asarray(positions, dtype=np.float64))
        )

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample:
        transformed = self.transform.sample_with_jacobian(
            np.asarray(positions, dtype=np.float64)
        )
        source = self.source.sample_with_jacobian(transformed.values)
        jacobians = np.einsum(
            "...ab,...bc->...ac", source.jacobians, transformed.jacobians
        )
        return VectorSample(source.values, jacobians)
