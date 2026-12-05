"""Top-level configuration for continuous world generation."""

from dataclasses import dataclass, field

from src.worldgen.climate.config import ClimateConfig
from src.worldgen.field.noise import NoiseConfig
from src.worldgen.field.warp import ShearWarpConfig
from src.worldgen.geology.config import GeologyConfig
from src.worldgen.hydrology.config import HydrologyConfig


@dataclass(frozen=True, slots=True)
class PlanetConfig:
    radius_m: float = 6_371_000.0
    rotation_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    orbital_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class WorldgenConfig:
    seed: int = 123
    subdivision_frequency: int = 200
    geology: GeologyConfig = field(default_factory=GeologyConfig)
    planet: PlanetConfig = field(default_factory=PlanetConfig)
    climate: ClimateConfig = field(default_factory=ClimateConfig)
    hydrology: HydrologyConfig = field(default_factory=HydrologyConfig)
    warp: ShearWarpConfig = field(
        default_factory=lambda: ShearWarpConfig(
            iterations=4, amplitude=0.24, lacunarity=1.7, gain=0.65
        )
    )
    warp_noise: NoiseConfig = field(
        default_factory=lambda: NoiseConfig(
            octaves=3, base_frequency=1.2, lacunarity=2.0, persistence=0.5
        )
    )
