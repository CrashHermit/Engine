"""Compose scalar noise with the generic invertible shear transform."""

from dataclasses import dataclass, replace

import numpy as np

from src.worldgen.field.noise import (
    NoiseConfig,
    normalized_noise,
    normalized_noise_with_gradient,
    normalized_noise_with_hessian,
    normalized_noise_with_third_derivatives,
)
from src.worldgen.field.warp import ShearWarpConfig, ShearWarpField


@dataclass(frozen=True, slots=True)
class NoiseShearField:
    """Seeded normalized-noise channels used as 2D shear offsets."""

    noise_config: NoiseConfig
    seed: int

    def _inputs(self, plane_positions, iteration, axis, frequency_multiplier):
        positions = np.insert(plane_positions, axis, 0.0, axis=1)
        config = replace(
            self.noise_config,
            base_frequency=self.noise_config.base_frequency * frequency_multiplier,
        )
        seed = self.seed + 1013 * iteration + (11, 37, 71)[axis]
        return positions, config, seed

    @staticmethod
    def _plane_axes(axis: int) -> list[int]:
        return [index for index in range(3) if index != axis]

    def sample(self, plane_positions, iteration, axis, frequency_multiplier):
        positions, config, seed = self._inputs(
            plane_positions, iteration, axis, frequency_multiplier
        )
        return 2.0 * normalized_noise(positions, config, seed=seed) - 1.0

    def sample_with_gradient(
        self, plane_positions, iteration, axis, frequency_multiplier
    ):
        positions, config, seed = self._inputs(
            plane_positions, iteration, axis, frequency_multiplier
        )
        sample = normalized_noise_with_gradient(positions, config, seed=seed)
        axes = self._plane_axes(axis)
        return 2.0 * sample.values - 1.0, 2.0 * sample.gradients[:, axes]

    def sample_with_hessian(
        self, plane_positions, iteration, axis, frequency_multiplier
    ):
        positions, config, seed = self._inputs(
            plane_positions, iteration, axis, frequency_multiplier
        )
        sample = normalized_noise_with_hessian(positions, config, seed=seed)
        axes = self._plane_axes(axis)
        return (
            2.0 * sample.values - 1.0,
            2.0 * sample.gradients[:, axes],
            2.0 * sample.hessians[:, axes][:, :, axes],
        )

    def sample_with_third_derivatives(
        self, plane_positions, iteration, axis, frequency_multiplier
    ):
        positions, config, seed = self._inputs(
            plane_positions, iteration, axis, frequency_multiplier
        )
        sample = normalized_noise_with_third_derivatives(positions, config, seed=seed)
        axes = self._plane_axes(axis)
        return (
            2.0 * sample.values - 1.0,
            2.0 * sample.gradients[:, axes],
            2.0 * sample.hessians[:, axes][:, :, axes],
            2.0 * sample.third_derivatives[:, axes][:, :, axes][:, :, :, axes],
        )


def build_noise_shear_warp(
    noise_config: NoiseConfig,
    warp_config: ShearWarpConfig,
    *,
    seed: int,
) -> ShearWarpField:
    """Build an invertible shear transform from independent noise channels."""
    return ShearWarpField(warp_config, NoiseShearField(noise_config, seed))
