"""Compose hydrological processes from explicit field dependencies."""

from src.worldgen.hydrology.config import HydrologyConfig
from src.worldgen.hydrology.field import HydrologyField
from src.worldgen.hydrology.ocean import OceanField


def generate_hydrology_field(config: HydrologyConfig) -> HydrologyField:
    return HydrologyField(OceanField(config.ocean))
