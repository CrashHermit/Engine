"""Composable volumetric coordinate transforms for spatial fields."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.worldgen.field.differential import (
    VectorHessianSample,
    VectorSample,
    VectorThirdDerivativeSample,
)


class ShearField(Protocol):
    """Plane scalar field for one shear channel."""

    def sample(
        self,
        plane_positions: np.ndarray,
        iteration: int,
        axis: int,
        frequency_multiplier: float,
    ) -> np.ndarray: ...

    def sample_with_gradient(
        self,
        plane_positions: np.ndarray,
        iteration: int,
        axis: int,
        frequency_multiplier: float,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def sample_with_hessian(
        self,
        plane_positions: np.ndarray,
        iteration: int,
        axis: int,
        frequency_multiplier: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def sample_with_third_derivatives(
        self,
        plane_positions: np.ndarray,
        iteration: int,
        axis: int,
        frequency_multiplier: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass(frozen=True, slots=True)
class ShearWarpConfig:
    iterations: int = 4
    amplitude: float = 0.24
    lacunarity: float = 1.7
    gain: float = 0.65


@dataclass(frozen=True, slots=True)
class ShearWarpField:
    """Compose scalar shears into an invertible coordinate mapping."""

    config: ShearWarpConfig
    shear: ShearField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Map Cartesian coordinates into the sheared coordinate space."""
        return self._transform(positions, inverse=False)

    def inverse(self, positions: np.ndarray) -> np.ndarray:
        """Map sheared coordinates back into the original coordinate space."""
        return self._transform(positions, inverse=True)

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample:
        """Map coordinates and return the exact derivative of the shear chain."""
        return self._transform_with_jacobian(positions, inverse=False)

    def inverse_with_jacobian(self, positions: np.ndarray) -> VectorSample:
        """Invert coordinates and return the exact inverse-map Jacobian."""
        return self._transform_with_jacobian(positions, inverse=True)

    def sample_with_hessian(self, positions: np.ndarray) -> VectorHessianSample:
        """Map coordinates and return exact first and second derivatives."""
        return self._transform_with_hessian(positions, inverse=False)

    def inverse_with_hessian(self, positions: np.ndarray) -> VectorHessianSample:
        """Invert coordinates and return exact first and second derivatives."""
        return self._transform_with_hessian(positions, inverse=True)

    def sample_with_third_derivatives(
        self, positions: np.ndarray
    ) -> VectorThirdDerivativeSample:
        return self._transform_with_third_derivatives(positions, inverse=False)

    def inverse_with_third_derivatives(
        self, positions: np.ndarray
    ) -> VectorThirdDerivativeSample:
        return self._transform_with_third_derivatives(positions, inverse=True)

    def _transform_with_third_derivatives(
        self, positions: np.ndarray, *, inverse: bool
    ) -> VectorThirdDerivativeSample:
        transformed = np.array(positions, dtype=np.float64, copy=True)
        jacobians = np.broadcast_to(np.eye(3), (len(transformed), 3, 3)).copy()
        hessians = np.zeros((len(transformed), 3, 3, 3), dtype=np.float64)
        thirds = np.zeros((len(transformed), 3, 3, 3, 3), dtype=np.float64)
        if (
            len(transformed) == 0
            or self.config.iterations == 0
            or self.config.amplitude == 0.0
        ):
            return VectorThirdDerivativeSample(transformed, jacobians, hessians, thirds)
        direction = -1.0 if inverse else 1.0
        iterations = (
            range(self.config.iterations - 1, -1, -1)
            if inverse
            else range(self.config.iterations)
        )
        axes = range(2, -1, -1) if inverse else range(3)
        for iteration in iterations:
            scale = direction * self.config.amplitude * self.config.gain**iteration
            frequency_multiplier = self.config.lacunarity**iteration
            for axis in axes:
                plane_positions = np.delete(transformed, axis, axis=1)
                offsets, plane_gradients, plane_hessians, plane_thirds = (
                    self.shear.sample_with_third_derivatives(
                        plane_positions, iteration, axis, frequency_multiplier
                    )
                )
                other_axes = [index for index in range(3) if index != axis]
                local = np.broadcast_to(np.eye(3), (len(transformed), 3, 3)).copy()
                local[:, axis, other_axes] += scale * plane_gradients
                local_hessians = np.zeros_like(hessians)
                local_thirds = np.zeros_like(thirds)
                for pi, i in enumerate(other_axes):
                    for pj, j in enumerate(other_axes):
                        local_hessians[:, axis, i, j] = (
                            scale * plane_hessians[:, pi, pj]
                        )
                        for pk, k in enumerate(other_axes):
                            local_thirds[:, axis, i, j, k] = (
                                scale * plane_thirds[:, pi, pj, pk]
                            )
                next_thirds = np.einsum("nab,nbijk->naijk", local, thirds)
                next_thirds += np.einsum(
                    "nabc,nbij,nck->naijk", local_hessians, hessians, jacobians
                )
                next_thirds += np.einsum(
                    "nabc,nbik,ncj->naijk", local_hessians, hessians, jacobians
                )
                next_thirds += np.einsum(
                    "nabc,nbi,ncjk->naijk", local_hessians, jacobians, hessians
                )
                next_thirds += np.einsum(
                    "nabcd,nbi,ncj,ndk->naijk",
                    local_thirds,
                    jacobians,
                    jacobians,
                    jacobians,
                )
                next_hessians = np.einsum("nab,nbij->naij", local, hessians)
                next_hessians += np.einsum(
                    "nabc,nbi,ncj->naij", local_hessians, jacobians, jacobians
                )
                next_jacobians = np.einsum("nab,nbj->naj", local, jacobians)
                transformed[:, axis] += scale * offsets
                thirds, hessians, jacobians = next_thirds, next_hessians, next_jacobians
        return VectorThirdDerivativeSample(transformed, jacobians, hessians, thirds)

    def _transform_with_hessian(
        self, positions: np.ndarray, *, inverse: bool
    ) -> VectorHessianSample:
        transformed = np.array(positions, dtype=np.float64, copy=True)
        jacobians = np.broadcast_to(np.eye(3), (len(transformed), 3, 3)).copy()
        hessians = np.zeros((len(transformed), 3, 3, 3), dtype=np.float64)
        if (
            len(transformed) == 0
            or self.config.iterations == 0
            or self.config.amplitude == 0.0
        ):
            return VectorHessianSample(transformed, jacobians, hessians)
        direction = -1.0 if inverse else 1.0
        iterations = (
            range(self.config.iterations - 1, -1, -1)
            if inverse
            else range(self.config.iterations)
        )
        axes = range(2, -1, -1) if inverse else range(3)
        for iteration in iterations:
            scale = direction * self.config.amplitude * self.config.gain**iteration
            frequency_multiplier = self.config.lacunarity**iteration
            for axis in axes:
                plane_positions = np.delete(transformed, axis, axis=1)
                offsets, plane_gradients, plane_hessians = (
                    self.shear.sample_with_hessian(
                        plane_positions, iteration, axis, frequency_multiplier
                    )
                )
                other_axes = [index for index in range(3) if index != axis]
                local = np.broadcast_to(np.eye(3), (len(transformed), 3, 3)).copy()
                local[:, axis, other_axes] += scale * plane_gradients
                local_hessians = np.zeros_like(hessians)
                for plane_i, input_i in enumerate(other_axes):
                    for plane_j, input_j in enumerate(other_axes):
                        local_hessians[:, axis, input_i, input_j] = (
                            scale * plane_hessians[:, plane_i, plane_j]
                        )
                hessians = np.einsum("nab,nbij->naij", local, hessians)
                hessians += np.einsum(
                    "nabc,nbi,ncj->naij",
                    local_hessians,
                    jacobians,
                    jacobians,
                )
                transformed[:, axis] += scale * offsets
                jacobians = np.einsum("nab,nbj->naj", local, jacobians)
        return VectorHessianSample(transformed, jacobians, hessians)

    def _transform_with_jacobian(
        self, positions: np.ndarray, *, inverse: bool
    ) -> VectorSample:
        transformed = np.array(positions, dtype=np.float64, copy=True)
        jacobians = np.broadcast_to(np.eye(3), (len(transformed), 3, 3)).copy()
        if (
            len(transformed) == 0
            or self.config.iterations == 0
            or self.config.amplitude == 0.0
        ):
            return VectorSample(transformed, jacobians)
        direction = -1.0 if inverse else 1.0
        iterations = (
            range(self.config.iterations - 1, -1, -1)
            if inverse
            else range(self.config.iterations)
        )
        axes = range(2, -1, -1) if inverse else range(3)
        for iteration in iterations:
            scale = direction * self.config.amplitude * self.config.gain**iteration
            frequency_multiplier = self.config.lacunarity**iteration
            for axis in axes:
                plane_positions = np.delete(transformed, axis, axis=1)
                offsets, plane_gradients = self.shear.sample_with_gradient(
                    plane_positions, iteration, axis, frequency_multiplier
                )
                other_axes = [index for index in range(3) if index != axis]
                local = np.broadcast_to(np.eye(3), (len(transformed), 3, 3)).copy()
                local[:, axis, other_axes] += scale * plane_gradients
                transformed[:, axis] += scale * offsets
                jacobians = np.einsum("nij,njk->nik", local, jacobians)
        return VectorSample(transformed, jacobians)

    def _transform(self, positions: np.ndarray, *, inverse: bool) -> np.ndarray:
        transformed = np.array(positions, dtype=np.float64, copy=True)
        if (
            len(transformed) == 0
            or self.config.iterations == 0
            or self.config.amplitude == 0.0
        ):
            return transformed

        direction = -1.0 if inverse else 1.0
        iterations = (
            range(self.config.iterations - 1, -1, -1)
            if inverse
            else range(self.config.iterations)
        )
        axes = range(2, -1, -1) if inverse else range(3)
        for iteration in iterations:
            scale = self.config.amplitude * self.config.gain**iteration
            frequency_multiplier = self.config.lacunarity**iteration
            for axis in axes:
                plane_positions = np.delete(transformed, axis, axis=1)
                offsets = self.shear.sample(
                    plane_positions, iteration, axis, frequency_multiplier
                )
                transformed[:, axis] += direction * scale * offsets
        return transformed
