"""Local directional gully imprint; not a runoff or sediment simulation."""

from dataclasses import dataclass
from itertools import product
from typing import Protocol

import numpy as np

from src.worldgen.field.differential import ScalarSample
from src.worldgen.utilities.curves import smoothstep


class ElevationGradientSource(Protocol):
    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample: ...


@dataclass(frozen=True, slots=True)
class DirectionalErosionField:
    """Signed radius-fraction height adjustment at unit-sphere XYZ positions.

    Wavelength is in unit-sphere chord units; depth is a fraction of radius.
    Each octave uses the previous octave's steering slope, not an exact
    derivative of the output. Only values are exposed.
    """

    elevation: ElevationGradientSource
    wavelength: float
    depth: float
    octaves: int = 2
    steering: float = 1.0
    straight_gullies: bool = False
    stacked_fading: bool = False

    def sample(self, positions: np.ndarray) -> np.ndarray:
        points = np.asarray(positions, dtype=np.float64)
        cuts = np.zeros(len(points))
        if len(points) and self.depth and self.octaves:
            gradients = self.elevation.sample_with_gradient(points).gradients
            slope = gradients - np.sum(gradients * points, axis=1)[:, None] * points
            fade = smoothstep(np.linalg.norm(slope, axis=1) / 0.03)
            mask = np.ones(len(points))
            target = np.zeros(len(points))
            for octave in range(self.octaves):
                wavelength = self.wavelength * 0.5**octave
                depth = self.depth * 0.5**octave
                across = np.cross(points, slope)
                across /= np.maximum(np.linalg.norm(across, axis=1), 1e-12)[:, None]
                phase, phase_slope = _stripe_blend(points / wavelength, across)
                visible = target + mask * (phase - target)
                cuts -= depth * fade * (0.5 - 0.5 * visible)
                if self.stacked_fading:
                    target = visible
                    mask *= smoothstep(np.abs(phase_slope) / (0.45 * np.pi))
                steer = (
                    np.pi * np.sign(phase_slope)
                    if self.straight_gullies
                    else phase_slope
                )
                slope += (self.steering * depth * fade * steer / wavelength)[
                    :, None
                ] * across
        cuts.setflags(write=False)
        return cuts


def _stripe_blend(
    points: np.ndarray, across: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    cells = np.floor(points)
    fraction = smoothstep(points - cells)
    value = np.zeros(len(points))
    slope = np.zeros(len(points))
    for corner in product((0, 1), repeat=3):
        offset = np.asarray(corner)
        lattice = cells + offset
        # Shared lattice pivots keep adjacent queries continuous across cell faces.
        phase_hash = lattice @ np.array([12.9898, 78.233, 37.719])
        jitter = 0.5 * np.sin(phase_hash[:, None] + np.arange(3) * 2.4)
        phase = 2 * np.pi * np.sum((points - lattice - jitter) * across, axis=1)
        weight = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
        value += weight * np.cos(phase)
        slope -= np.pi * weight * np.sin(phase)
    return value, slope
