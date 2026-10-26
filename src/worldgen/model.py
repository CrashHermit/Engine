"""Sampled world artifact produced by the continuous field engine."""

from dataclasses import dataclass

from src.worldgen.climate.model import ClimateSample
from src.worldgen.geometry.mesh import Mesh
from src.worldgen.geology.model import GeologySample
from src.worldgen.world import WorldField


@dataclass(frozen=True, slots=True)
class GeneratedWorld:
    mesh: Mesh
    geology: GeologySample
    radius_m: float
    field: WorldField
    climate: ClimateSample
