"""Broad precipitation tendency responding to an independent ascent field."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.protocols import ScalarField


@dataclass(frozen=True, slots=True)
class PrecipitationConfig:
    """Dimensionless background and signed-ascent contrast, not rainfall units.

    For ascent in [-1, 1], valid settings obey
    0 <= background - contrast <= background + contrast <= 1.
    Inputs are trusted; no clipping or repair is applied.
    """

    background: float = 0.5
    contrast: float = 0.4


@dataclass(frozen=True, slots=True)
class PrecipitationField:
    """Ocean-planet baseline with abundant moisture and no terrain obstacles.

    This is a precipitation tendency, not measured precipitation, humidity or
    surface wetness. It consumes ascent, not wind speed or solar exposure.
    """

    ascent: ScalarField
    config: PrecipitationConfig

    def sample_from_ascent(self, ascent: np.ndarray) -> np.ndarray:
        """Apply the response to supplied same-query ascent values."""
        values = self.config.background + self.config.contrast * np.asarray(
            ascent, dtype=np.float64
        )
        values.setflags(write=False)
        return values

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.sample_from_ascent(self.ascent.sample(positions))

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        ascent = self.ascent.sample_with_gradient(positions)
        return ScalarSample(
            self.sample_from_ascent(ascent.values),
            self.config.contrast * ascent.gradients,
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        ascent = self.ascent.sample_with_hessian(positions)
        return ScalarHessianSample(
            self.sample_from_ascent(ascent.values),
            self.config.contrast * ascent.gradients,
            self.config.contrast * ascent.hessians,
        )
