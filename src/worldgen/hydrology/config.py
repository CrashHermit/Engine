"""Configuration of hydrology-owned processes."""

from dataclasses import dataclass, field

from src.worldgen.hydrology.ocean import OceanConfig


@dataclass(frozen=True, slots=True)
class HydrologyConfig:
    ocean: OceanConfig = field(default_factory=OceanConfig)
