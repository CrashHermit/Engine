"""Continuous additive terrain-height variation throughout 3D space."""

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
class TerrainVariationConfig:
    """Noise amplitude as a percentage of planetary radius."""

    amplitude_percent: float = 0.0047
    noise: NoiseConfig = field(
        default_factory=lambda: NoiseConfig(
            octaves=4,
            base_frequency=4.0,
            lacunarity=2.0,
            persistence=0.5,
        )
    )


@dataclass(frozen=True, slots=True)
class TerrainVariationField:
    config: TerrainVariationConfig
    noise_seed: int

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Return zero-centered terrain variation as a fraction of planet radius."""
        query = np.asarray(positions, dtype=np.float64)
        amplitude_m = self.config.amplitude_percent * (1.0 / 100.0)
        if amplitude_m == 0.0 or len(query) == 0:
            values = np.zeros(len(query), dtype=np.float64)
        else:
            noise = normalized_noise(query, self.config.noise, seed=self.noise_seed)
            values = (2.0 * noise - 1.0) * amplitude_m
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Return radius-fraction variation and its Cartesian XYZ gradient."""
        query = np.asarray(positions, dtype=np.float64)
        amplitude_m = self.config.amplitude_percent * (1.0 / 100.0)
        if len(query) == 0 or amplitude_m == 0.0:
            return ScalarSample(
                self.sample(query), np.zeros((len(query), 3), dtype=np.float64)
            )
        noise = normalized_noise_with_gradient(
            query, self.config.noise, seed=self.noise_seed
        )
        values = (2.0 * noise.values - 1.0) * amplitude_m
        gradients = (2.0 * self.config.amplitude_percent / 100.0) * noise.gradients
        return ScalarSample(values, gradients)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        """Return radius-fraction variation and its Cartesian XYZ Hessian."""
        query = np.asarray(positions, dtype=np.float64)
        amplitude_m = self.config.amplitude_percent * (1.0 / 100.0)
        if len(query) == 0 or amplitude_m == 0.0:
            return ScalarHessianSample(
                self.sample(query),
                np.zeros((len(query), 3), dtype=np.float64),
                np.zeros((len(query), 3, 3), dtype=np.float64),
            )
        noise = normalized_noise_with_hessian(
            query, self.config.noise, seed=self.noise_seed
        )
        values = (2.0 * noise.values - 1.0) * amplitude_m
        factor = 2.0 * self.config.amplitude_percent / 100.0
        return ScalarHessianSample(
            values, factor * noise.gradients, factor * noise.hessians
        )
