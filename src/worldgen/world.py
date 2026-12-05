"""Mesh-independent composition of geology, climate and hydrology fields."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.climate.field import ClimateField
from src.worldgen.climate.model import ClimateSample
from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.differential import (
    scale_scalar_hessian_sample,
    scale_scalar_sample,
)
from src.worldgen.geology.field import GeologyField
from src.worldgen.geology.model import GeologySample
from src.worldgen.hydrology.field import HydrologyField


@dataclass(frozen=True, slots=True)
class WorldSample:
    """Geology and climate values at arbitrary query positions."""

    geology: GeologySample
    climate: ClimateSample


@dataclass(frozen=True, slots=True)
class WorldField:
    """Expose world-coordinate domains and explicit geology/climate snapshots."""

    geology: GeologyField
    climate: ClimateField
    hydrology: HydrologyField

    def sample_world(self, positions: np.ndarray) -> WorldSample:
        """Sample nonzero planet-centered positions without a mesh or radius.

        The origin is excluded because the climate's latitude is undefined there.
        Individual geological fields retain their own Cartesian query domains.
        """
        world_positions = np.asarray(positions, dtype=np.float64)
        return WorldSample(
            self.geology.sample(world_positions),
            self.climate.sample(world_positions),
        )

    def sample_elevation_meters(
        self, positions: np.ndarray, *, radius_m: float
    ) -> np.ndarray:
        """Sample radius-fraction elevation and convert it to meters."""
        elevation_m = self.geology.elevation.sample(positions) * radius_m
        elevation_m.setflags(write=False)
        return elevation_m

    def sample_elevation_meters_with_gradient(
        self, positions: np.ndarray, *, radius_m: float
    ) -> ScalarSample:
        """Return height in meters and its gradient per unit Cartesian coordinate."""
        return scale_scalar_sample(
            self.geology.elevation.sample_with_gradient(positions), radius_m
        )

    def sample_elevation_meters_with_hessian(
        self, positions: np.ndarray, *, radius_m: float
    ) -> ScalarHessianSample:
        """Return meter heights and derivatives per normalized XYZ coordinate."""
        return scale_scalar_hessian_sample(
            self.geology.elevation.sample_with_hessian(positions), radius_m
        )
