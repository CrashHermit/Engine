"""Tilt-aware quadrupole approximation of annual-average solar exposure."""

from dataclasses import dataclass, field

import numpy as np

from src.worldgen.field.axis import RadialAxialCoordinateField
from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    compose_scalar_hessian_sample,
    compose_scalar_sample,
)


@dataclass(frozen=True, slots=True)
class SolarExposureField:
    """Annual exposure relative to the global mean, not a temperature or 0–1 mask.

    Q = 1 - (5/8) P2(cos(tilt)) P2(sine_latitude), P2(x) = (3x² - 1)/2.
    This is the second-order Legendre approximation for a circular orbit,
    averaged over the day and year. Higher-order latitude structure is omitted;
    in particular, zero tilt does not give exactly zero exposure at the poles.
    All nonzero Cartesian positions are valid; the origin has no latitude.
    """

    latitude: RadialAxialCoordinateField
    orbital_normal: tuple[float, float, float]
    _quadrupole_coefficient: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        normal = np.asarray(self.orbital_normal, dtype=np.float64)
        normal = normal / np.linalg.norm(normal)
        cosine_tilt = np.dot(self.latitude.axis.direction, normal)
        coefficient = (5.0 / 8.0) * (3.0 * cosine_tilt**2 - 1.0) / 2.0
        object.__setattr__(self, "orbital_normal", tuple(float(x) for x in normal))
        object.__setattr__(self, "_quadrupole_coefficient", float(coefficient))

    def sample_from_latitude(self, sine_latitude: np.ndarray) -> np.ndarray:
        """Evaluate the annual profile from dimensionless sine latitude."""
        mu = np.asarray(sine_latitude, dtype=np.float64)
        values = 1.0 - self._quadrupole_coefficient * (3.0 * mu * mu - 1.0) / 2.0
        values.setflags(write=False)
        return values

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.sample_from_latitude(self.latitude.sample(positions))

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        latitude = self.latitude.sample_with_gradient(positions)
        first = -3.0 * self._quadrupole_coefficient * latitude.values
        return compose_scalar_sample(
            latitude, self.sample_from_latitude(latitude.values), first
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        latitude = self.latitude.sample_with_hessian(positions)
        first = -3.0 * self._quadrupole_coefficient * latitude.values
        second = np.full_like(latitude.values, -3.0 * self._quadrupole_coefficient)
        return compose_scalar_hessian_sample(
            latitude, self.sample_from_latitude(latitude.values), first, second
        )
