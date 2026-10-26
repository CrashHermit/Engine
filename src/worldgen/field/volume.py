"""Compact spherical-volume influence in unrestricted Cartesian space."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.utilities.curves import (
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
)


@dataclass(frozen=True, slots=True)
class SphericalVolumeConfig:
    """Lengths use the query coordinate units, not meters or percentages.

    The positive transition width is the full radial transition span, centered
    on radius. It is smaller than twice radius, leaving a constant interior.
    """

    radius: float = 1.0
    transition_width: float = 0.02
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class SphericalVolumeField:
    """One inside, zero outside, with a C2 radial transition.

    Radius is the half-influence surface, not the outer support. This generic
    volume says nothing about terrain, water presence or planetary scale.
    """

    config: SphericalVolumeConfig = SphericalVolumeConfig()

    def sample(self, positions: np.ndarray) -> np.ndarray:
        offsets = np.asarray(positions, dtype=np.float64) - self.config.center
        distances = np.linalg.norm(offsets, axis=1)
        parameter = (
            0.5 + (distances - self.config.radius) / self.config.transition_width
        )
        values = 1.0 - smoothstep(parameter)
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        offsets = np.asarray(positions, dtype=np.float64) - self.config.center
        distances = np.linalg.norm(offsets, axis=1)
        width = self.config.transition_width
        parameter = 0.5 + (distances - self.config.radius) / width
        values = 1.0 - smoothstep(parameter)
        gradients = np.zeros((len(offsets), 3), dtype=np.float64)
        active = (parameter > 0.0) & (parameter < 1.0)
        # The center is in the constant interior, never in this radial branch.
        units = offsets[active] / distances[active, None]
        first = -smoothstep_derivative(parameter[active]) / width
        gradients[active] = first[:, None] * units
        return ScalarSample(values, gradients)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        offsets = np.asarray(positions, dtype=np.float64) - self.config.center
        distances = np.linalg.norm(offsets, axis=1)
        width = self.config.transition_width
        parameter = 0.5 + (distances - self.config.radius) / width
        values = 1.0 - smoothstep(parameter)
        gradients = np.zeros((len(offsets), 3), dtype=np.float64)
        hessians = np.zeros((len(offsets), 3, 3), dtype=np.float64)
        active = (parameter > 0.0) & (parameter < 1.0)
        units = offsets[active] / distances[active, None]
        first = -smoothstep_derivative(parameter[active]) / width
        second = -smoothstep_second_derivative(parameter[active]) / width**2
        radial = units[:, :, None] * units[:, None, :]
        gradients[active] = first[:, None] * units
        hessians[active] = second[:, None, None] * radial + (first / distances[active])[
            :, None, None
        ] * (np.eye(3) - radial)
        return ScalarHessianSample(values, gradients, hessians)
