"""Continuous circulation fields with zonal winds and ascent/descent tendency."""

from dataclasses import dataclass

import numpy as np


from src.worldgen.climate.ascent import AscentField
from src.worldgen.climate.model import CirculationSample
from src.worldgen.field.axis import AxialCoordinateField
from src.worldgen.field.differential import ScalarSample, VectorSample
from src.worldgen.field.motion import RotationField


@dataclass(frozen=True, slots=True)
class CirculationConfig:
    """Wind speed at unit distance from the axis and unit band magnitude."""

    base_speed_m_s: float = 10.0


@dataclass(frozen=True, slots=True)
class CirculationBandField:
    """Signed cosine circulation wave over the squared Cartesian axial coordinate."""

    axis: AxialCoordinateField

    def sample_from_axis(self, axial_coordinate: np.ndarray) -> np.ndarray:
        """Evaluate band strength from already sampled linear axial coordinates."""
        z = np.asarray(axial_coordinate, dtype=np.float64)
        result = -np.cos(2.0 * np.pi * z * z)
        result.setflags(write=False)
        return result

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Sample scalar band strength at arbitrary Cartesian positions."""
        return self.sample_from_axis(self.axis.sample(positions))

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Sample bands and their Cartesian analytic gradients."""
        axial = self.axis.sample_with_gradient(positions)
        z = axial.values
        phase = 2.0 * np.pi * z * z
        values = -np.cos(phase)
        derivative_z = 4.0 * np.pi * z * np.sin(phase)
        gradients = derivative_z[:, None] * axial.gradients
        return ScalarSample(values, gradients)


@dataclass(frozen=True, slots=True)
class ZonalWindField:
    """Cartesian circulation with raw rotational distance scaling and zonal bands."""

    rotation: RotationField
    bands: CirculationBandField
    base_speed_m_s: float

    def sample_from_band(
        self, positions: np.ndarray, band_strength: np.ndarray
    ) -> np.ndarray:
        """Scale raw rotation velocities by supplied signed band strengths."""
        points = np.asarray(positions, dtype=np.float64)
        bands = np.asarray(band_strength, dtype=np.float64)
        rotational = self.rotation.sample(points)
        values = self.base_speed_m_s * bands[:, None] * rotational
        values.setflags(write=False)
        return values

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Sample Cartesian winds at arbitrary positions."""
        points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_band(points, self.bands.sample(points))

    def sample_with_jacobian(self, positions: np.ndarray) -> VectorSample:
        """Sample winds and their exact analytic Cartesian Jacobians."""
        points = np.asarray(positions, dtype=np.float64)
        band_sample = self.bands.sample_with_gradient(points)
        rotation_sample = self.rotation.sample_with_jacobian(points)
        rotational = rotation_sample.values
        values = self.base_speed_m_s * band_sample.values[:, None] * rotational
        jacobians = self.base_speed_m_s * (
            band_sample.values[:, None, None] * rotation_sample.jacobians
            + rotational[:, :, None] * band_sample.gradients[:, None, :]
        )
        return VectorSample(values, jacobians)


@dataclass(frozen=True, slots=True)
class CirculationField:
    """Shared-axis zonal winds and independently accessible ascent tendency."""

    axis: AxialCoordinateField
    bands: CirculationBandField
    wind: ZonalWindField
    ascent: AscentField

    def sample(self, positions: np.ndarray) -> CirculationSample:
        """Sample circulation at nonzero positions; winds alone allow the origin."""
        points = np.asarray(positions, dtype=np.float64)
        axial = self.axis.sample(points)
        bands = self.bands.sample_from_axis(axial)
        winds = self.wind.sample_from_band(points, bands)
        ascent = self.ascent.sample(points)
        return CirculationSample(axial, bands, winds, ascent)
