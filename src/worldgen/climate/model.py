"""Immutable sampled climate quantities."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CirculationSample:
    """Linear axial coordinate, zonal bands/wind, and signed ascent tendency."""

    axial_coordinate: np.ndarray
    band_strength: np.ndarray
    wind_vectors_m_s: np.ndarray
    ascent_tendency: np.ndarray

    def __post_init__(self) -> None:
        self.axial_coordinate.setflags(write=False)
        self.band_strength.setflags(write=False)
        self.wind_vectors_m_s.setflags(write=False)
        self.ascent_tendency.setflags(write=False)


@dataclass(frozen=True, slots=True)
class ClimateSample:
    """Circulation, relative annual exposure and broad precipitation tendency."""

    circulation: CirculationSample
    solar_exposure: np.ndarray
    precipitation_tendency: np.ndarray

    def __post_init__(self) -> None:
        self.solar_exposure.setflags(write=False)
        self.precipitation_tendency.setflags(write=False)
