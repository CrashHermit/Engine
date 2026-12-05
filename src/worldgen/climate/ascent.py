"""Broad rising/descending-air tendency for an idealized ocean planet."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.axis import RadialAxialCoordinateField
from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    compose_scalar_hessian_sample,
    compose_scalar_sample,
)


@dataclass(frozen=True, slots=True)
class AscentField:
    """Signed cos(6 * latitude) proxy, not physical vertical velocity.

    Positive values favor ascent at the equator and around 60 degrees;
    negative values favor descent around 30 degrees and at the poles.
    The field is radially invariant and undefined at the planet-center origin.
    """

    latitude: RadialAxialCoordinateField

    def sample_from_latitude(self, sine_latitude: np.ndarray) -> np.ndarray:
        """Evaluate the circulation profile without inverse trigonometry."""
        mu = np.asarray(sine_latitude, dtype=np.float64)
        squared = mu * mu
        values = 1.0 + squared * (-18.0 + squared * (48.0 - 32.0 * squared))
        values.setflags(write=False)
        return values

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.sample_from_latitude(self.latitude.sample(positions))

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        latitude = self.latitude.sample_with_gradient(positions)
        mu = latitude.values
        squared = mu * mu
        first = mu * (-36.0 + squared * (192.0 - 192.0 * squared))
        return compose_scalar_sample(latitude, self.sample_from_latitude(mu), first)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        latitude = self.latitude.sample_with_hessian(positions)
        mu = latitude.values
        squared = mu * mu
        first = mu * (-36.0 + squared * (192.0 - 192.0 * squared))
        second = -36.0 + squared * (576.0 - 960.0 * squared)
        return compose_scalar_hessian_sample(
            latitude, self.sample_from_latitude(mu), first, second
        )
