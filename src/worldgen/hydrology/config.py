"""Configuration of hydrology-owned processes."""

from dataclasses import dataclass, field

from src.worldgen.hydrology.sea_level import SeaLevelConfig


@dataclass(frozen=True, slots=True)
class HydrologyConfig:
    sea_level: SeaLevelConfig = field(default_factory=SeaLevelConfig)
    ocean_transition_width: float = 0.1  # Positive width in continental-weight units.
