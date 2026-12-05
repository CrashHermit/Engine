"""Construct independent sea-level reference and water-field capabilities."""

from src.worldgen.field.compose import ResponseScalarField, WarpedScalarField
from src.worldgen.field.protocols import ScalarField
from src.worldgen.geometry.spherical import UnitSphereProjection
from src.worldgen.hydrology.config import HydrologyConfig
from src.worldgen.hydrology.field import HydrologyField
from src.worldgen.hydrology.ocean import CoastalMarginField, OceanInfluenceResponse
from src.worldgen.hydrology.sea_level import generate_sea_level_field


def generate_hydrology_field(
    config: HydrologyConfig, *, continental_weight: ScalarField, coastline_weight: float
) -> HydrologyField:
    sea_level = generate_sea_level_field(config.sea_level)
    surface_weight = WarpedScalarField(continental_weight, UnitSphereProjection())
    coastal_margin = CoastalMarginField(surface_weight, coastline_weight)
    ocean_influence = ResponseScalarField(
        coastal_margin, OceanInfluenceResponse(config.ocean_transition_width)
    )
    return HydrologyField(
        sea_level=sea_level,
        water=sea_level,
        coastal_margin=coastal_margin,
        ocean_influence=ocean_influence,
    )
