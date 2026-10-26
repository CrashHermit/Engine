"""Continuous material erodibility driven by source-space OpenSimplex2S noise."""

from dataclasses import dataclass, field

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.noise import (
    NoiseConfig,
    normalized_noise,
    normalized_noise_with_gradient,
    normalized_noise_with_hessian,
)


@dataclass(frozen=True, slots=True)
class ErodibilityConfig:
    """Material susceptibility, independent of terrain slope or erosion activity.

    Midpoint plus/minus variation_strength defines the configured range.
    Settings are trusted to keep that range within [0, 1].
    """

    midpoint: float = 0.5
    variation_strength: float = 0.35
    noise: NoiseConfig = field(
        default_factory=lambda: NoiseConfig(
            octaves=3, base_frequency=2.0, lacunarity=2.0, persistence=0.5
        )
    )


@dataclass(frozen=True, slots=True)
class ErodibilityField:
    """Sample material erodibility: zero is resistant, one is easily eroded."""

    config: ErodibilityConfig
    noise_seed: int

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Return dimensionless erodibility at arbitrary source XYZ positions."""
        noise = normalized_noise(
            np.asarray(positions, dtype=np.float64),
            self.config.noise,
            seed=self.noise_seed,
        )
        values = self.config.midpoint + self.config.variation_strength * (
            2.0 * noise - 1.0
        )
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Return erodibility and its analytic source-coordinate gradient."""
        noise = normalized_noise_with_gradient(
            np.asarray(positions, dtype=np.float64),
            self.config.noise,
            seed=self.noise_seed,
        )
        return ScalarSample(
            self.config.midpoint
            + self.config.variation_strength * (2.0 * noise.values - 1.0),
            (2.0 * self.config.variation_strength) * noise.gradients,
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        """Return erodibility and its analytic source-coordinate curvature."""
        noise = normalized_noise_with_hessian(
            np.asarray(positions, dtype=np.float64),
            self.config.noise,
            seed=self.noise_seed,
        )
        return ScalarHessianSample(
            self.config.midpoint
            + self.config.variation_strength * (2.0 * noise.values - 1.0),
            (2.0 * self.config.variation_strength) * noise.gradients,
            (2.0 * self.config.variation_strength) * noise.hessians,
        )
