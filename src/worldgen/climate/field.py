"""Compose independently queryable, world-space climate fields."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.climate.circulation import CirculationField
from src.worldgen.climate.model import ClimateSample
from src.worldgen.climate.temperature import LatitudeTemperatureField
from src.worldgen.climate.wetness import LatitudeWetnessField


@dataclass(frozen=True, slots=True)
class ClimateField:
    """Prevailing circulation, temperature, and wetness around a shared axis."""

    circulation: CirculationField
    temperature: LatitudeTemperatureField
    wetness: LatitudeWetnessField

    def sample(self, positions: np.ndarray) -> ClimateSample:
        """Share axial values across circulation, temperature, and wetness."""
        circulation = self.circulation.sample(positions)
        temperature = self.temperature.sample_from_axis(circulation.axial_coordinate)
        wetness = self.wetness.sample_from_axis(circulation.axial_coordinate)
        return ClimateSample(circulation, temperature, wetness)
