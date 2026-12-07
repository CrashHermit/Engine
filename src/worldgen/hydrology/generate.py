"""Construct independent sea-level reference and water-field capabilities."""

from src.worldgen.hydrology.config import HydrologyConfig
from src.worldgen.hydrology.field import HydrologyField
from src.worldgen.hydrology.sea_level import generate_sea_level_field


def generate_hydrology_field(config: HydrologyConfig) -> HydrologyField:
    sea_level = generate_sea_level_field(config.sea_level)
    return HydrologyField(sea_level=sea_level, water=sea_level)
