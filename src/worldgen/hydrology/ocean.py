"""Potential water volume defined solely by the sea-level surface."""

from dataclasses import dataclass, field

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.volume import SphericalVolumeConfig, SphericalVolumeField


@dataclass(frozen=True, slots=True)
class OceanConfig:
    """Sea-level height and full transition width as percentages of planet radius.

    The sampling planet has normalized radius one; physical radius only converts
    these lengths to meters. The transition is centered on the sea-level radius.
    """

    sea_level_height_percent: float = 0.0
    transition_width_percent: float = 2.0


@dataclass(frozen=True, slots=True)
class OceanField:
    """Filled sea-level volume, independent of crust and terrain elevation.

    This potential volume can intersect solid ground. It does not establish
    exposed water, depth, shoreline or connectivity. Exclusions can be composed
    separately later; the sea-level surface is unwarped world-space geometry.
    """

    config: OceanConfig = OceanConfig()
    sea_level: SphericalVolumeField = field(init=False)

    def __post_init__(self) -> None:
        sea_level = SphericalVolumeField(
            SphericalVolumeConfig(
                radius=1.0 + self.config.sea_level_height_percent / 100.0,
                transition_width=self.config.transition_width_percent / 100.0,
            )
        )
        object.__setattr__(self, "sea_level", sea_level)

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.sea_level.sample(positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return self.sea_level.sample_with_gradient(positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return self.sea_level.sample_with_hessian(positions)
