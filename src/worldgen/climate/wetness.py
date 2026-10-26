"""Smooth latitude wetness baselines over volumetric Cartesian coordinates."""

from dataclasses import dataclass, field

import numpy as np

from src.worldgen.field.axis import AxialCoordinateField
from src.worldgen.field.differential import ScalarSample
from src.worldgen.utilities.curves import smoothstep, smoothstep_derivative


@dataclass(frozen=True, slots=True)
class WetnessConfig:
    """Dimensionless climate wetness and the latitudes of its interior extrema.

    Levels are in [0, 1], with ordered latitudes strictly between 0 and 90
    degrees. Inputs are trusted; wetness is not rainfall or atmospheric humidity.
    """

    equator_wetness: float = 0.9
    subtropical_wetness: float = 0.15
    midlatitude_wetness: float = 0.7
    pole_wetness: float = 0.1
    subtropical_latitude_degrees: float = 30.0
    midlatitude_latitude_degrees: float = 60.0


@dataclass(frozen=True, slots=True)
class LatitudeWetnessField:
    """C2 wet/dry bands in squared axial coordinates, independent of geometry.

    Beyond the unit-sphere polar axial coordinates, retain the polar level.
    The axis is sampled without normalizing query positions or applying a warp.
    """

    axis: AxialCoordinateField
    config: WetnessConfig
    _segments: tuple[tuple[float, float, float, float, float], ...] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        knots = (
            0.0,
            float(np.sin(np.deg2rad(self.config.subtropical_latitude_degrees)) ** 2),
            float(np.sin(np.deg2rad(self.config.midlatitude_latitude_degrees)) ** 2),
            1.0,
        )
        levels = (
            self.config.equator_wetness,
            self.config.subtropical_wetness,
            self.config.midlatitude_wetness,
            self.config.pole_wetness,
        )
        object.__setattr__(
            self,
            "_segments",
            tuple(
                (low, high, 1.0 / (high - low), start, end - start)
                for low, high, start, end in zip(
                    knots[:-1], knots[1:], levels[:-1], levels[1:]
                )
            ),
        )

    def sample_from_axis(self, axial_coordinate: np.ndarray) -> np.ndarray:
        """Evaluate bands from a shared linear axial-coordinate query."""
        axial = np.asarray(axial_coordinate, dtype=np.float64)
        squared = axial * axial
        values = np.full(axial.shape, self.config.pole_wetness, dtype=np.float64)
        for low, high, inverse_span, start, difference in self._segments:
            active = (squared >= low) & (squared < high)
            position = (squared[active] - low) * inverse_span
            values[active] = start + difference * smoothstep(position)
        values.setflags(write=False)
        return values

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Sample dimensionless wetness at arbitrary unwarped XYZ positions."""
        return self.sample_from_axis(self.axis.sample(positions))

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Sample wetness and its analytic Cartesian gradient, including joins."""
        axial = self.axis.sample_with_gradient(positions)
        squared = axial.values * axial.values
        values = np.full(axial.values.shape, self.config.pole_wetness, dtype=np.float64)
        derivative = np.zeros(axial.values.shape, dtype=np.float64)
        for low, high, inverse_span, start, difference in self._segments:
            active = (squared >= low) & (squared < high)
            position = (squared[active] - low) * inverse_span
            values[active] = start + difference * smoothstep(position)
            derivative[active] = (
                2.0
                * axial.values[active]
                * difference
                * inverse_span
                * smoothstep_derivative(position)
            )
        return ScalarSample(values, derivative[:, None] * axial.gradients)
