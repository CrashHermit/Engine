"""Construct deterministic world-space climate fields."""

from src.worldgen.climate.ascent import AscentField
from src.worldgen.climate.circulation import (
    CirculationBandField,
    CirculationConfig,
    CirculationField,
    ZonalWindField,
)
from src.worldgen.climate.config import ClimateConfig
from src.worldgen.climate.field import ClimateField
from src.worldgen.climate.solar_exposure import SolarExposureField
from src.worldgen.climate.precipitation import PrecipitationField
from src.worldgen.field.axis import AxialCoordinateField, RadialAxialCoordinateField
from src.worldgen.field.motion import RotationField


def generate_circulation_field(
    config: CirculationConfig,
    axis_direction: tuple[float, float, float],
) -> CirculationField:
    """Build a zonal circulation field around the explicit axial direction."""
    axis = AxialCoordinateField(axis_direction)
    bands = CirculationBandField(axis)
    wind = ZonalWindField(
        rotation=RotationField(axis.direction),
        bands=bands,
        base_speed_m_s=config.base_speed_m_s,
    )
    ascent = AscentField(RadialAxialCoordinateField(axis))
    return CirculationField(axis=axis, bands=bands, wind=wind, ascent=ascent)


def generate_climate_field(
    config: ClimateConfig,
    axis_direction: tuple[float, float, float],
    orbital_normal: tuple[float, float, float],
) -> ClimateField:
    """Compose solar forcing and a circulation-driven precipitation baseline."""
    circulation = generate_circulation_field(config.circulation, axis_direction)
    exposure = SolarExposureField(circulation.ascent.latitude, orbital_normal)
    precipitation = PrecipitationField(circulation.ascent, config.precipitation)
    return ClimateField(circulation, exposure, precipitation)
