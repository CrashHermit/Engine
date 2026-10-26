"""Independently queryable hydrological fields."""

from dataclasses import dataclass

from src.worldgen.hydrology.ocean import OceanField


@dataclass(frozen=True, slots=True)
class HydrologyField:
    """Configured hydrological processes; querying remains explicit."""

    ocean: OceanField
