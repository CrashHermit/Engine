"""Configuration of hydrology-owned processes."""

from dataclasses import dataclass, field

from src.worldgen.hydrology.sea_level import SeaLevelConfig


@dataclass(frozen=True, slots=True)
class HydrologyConfig:
    sea_level: SeaLevelConfig = field(default_factory=SeaLevelConfig)
