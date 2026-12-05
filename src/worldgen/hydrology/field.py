"""Independently queryable hydrological fields."""

from dataclasses import dataclass

from src.worldgen.field.protocols import ScalarField
from src.worldgen.field.volume import SphericalVolumeField


@dataclass(frozen=True, slots=True)
class HydrologyField:
    """Separate reference geometry from independently composable water influence."""

    sea_level: SphericalVolumeField
    water: ScalarField
    coastal_margin: ScalarField
    ocean_influence: ScalarField
