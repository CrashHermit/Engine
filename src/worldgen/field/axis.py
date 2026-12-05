"""Cartesian axial coordinate fields."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample


@dataclass(frozen=True, slots=True)
class AxialCoordinateField:
    """Project Cartesian positions onto one normalized axial direction."""

    direction: np.ndarray

    def __post_init__(self) -> None:
        direction = np.array(self.direction, dtype=np.float64, copy=True)
        direction /= np.linalg.norm(direction)
        direction.setflags(write=False)
        object.__setattr__(self, "direction", direction)

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Return the linear axial coordinate for each Cartesian position."""
        points = np.asarray(positions, dtype=np.float64)
        values = np.einsum("ij,j->i", points, self.direction)
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Return axial coordinates and their constant Cartesian gradient."""
        points = np.asarray(positions, dtype=np.float64)
        values = np.einsum("ij,j->i", points, self.direction)
        gradients = np.broadcast_to(self.direction, points.shape).copy()
        return ScalarSample(values, gradients)


@dataclass(frozen=True, slots=True)
class RadialAxialCoordinateField:
    """Project directions from the origin onto an axis, independent of radius.

    The coordinate is undefined at the origin; query positions must be nonzero.
    Unlike AxialCoordinateField, this returns sine latitude off the unit sphere.
    """

    axis: AxialCoordinateField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        points = np.asarray(positions, dtype=np.float64)
        return self.axis.sample(points / np.linalg.norm(points, axis=1)[:, None])

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        points = np.asarray(positions, dtype=np.float64)
        radius = np.linalg.norm(points, axis=1)
        directions = points / radius[:, None]
        values = self.axis.sample(directions)
        gradients = (self.axis.direction - values[:, None] * directions) / radius[
            :, None
        ]
        return ScalarSample(values, gradients)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        points = np.asarray(positions, dtype=np.float64)
        radius = np.linalg.norm(points, axis=1)
        directions = points / radius[:, None]
        values = self.axis.sample(directions)
        gradients = (self.axis.direction - values[:, None] * directions) / radius[
            :, None
        ]
        cross = self.axis.direction[None, :, None] * directions[:, None, :]
        hessians = (
            values[:, None, None]
            * (3.0 * directions[:, :, None] * directions[:, None, :] - np.eye(3))
            - cross
            - np.swapaxes(cross, 1, 2)
        ) / radius[:, None, None] ** 2
        return ScalarHessianSample(values, gradients, hessians)
