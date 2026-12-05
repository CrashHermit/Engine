"""Compose independently queryable, world-space climate fields."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.climate.circulation import CirculationField
from src.worldgen.climate.model import ClimateSample
from src.worldgen.climate.solar_exposure import SolarExposureField
from src.worldgen.climate.precipitation import PrecipitationField


@dataclass(frozen=True, slots=True)
class ClimateField:
    """Circulation, annual solar exposure and broad precipitation tendency."""

    circulation: CirculationField
    solar_exposure: SolarExposureField
    precipitation: PrecipitationField

    def sample(self, positions: np.ndarray) -> ClimateSample:
        """Share circulation's ascent values with the precipitation response."""
        circulation = self.circulation.sample(positions)
        exposure = self.solar_exposure.sample(positions)
        precipitation = self.precipitation.sample_from_ascent(
            circulation.ascent_tendency
        )
        return ClimateSample(circulation, exposure, precipitation)
