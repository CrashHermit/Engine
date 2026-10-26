"""Configuration for continuous geological fields."""

from dataclasses import dataclass, field

from src.worldgen.field.boundary_motion import BoundaryMotionConfig
from src.worldgen.geology.coast import CoastalConfig
from src.worldgen.geology.convergence import ConvergenceConfig
from src.worldgen.geology.crust import CrustPartitionConfig
from src.worldgen.geology.material import MaterialBlendConfig
from src.worldgen.geology.density import CrustDensityConfig
from src.worldgen.geology.divergence import DivergenceConfig
from src.worldgen.geology.erodibility import ErodibilityConfig
from src.worldgen.geology.fault import FaultConfig
from src.worldgen.geology.impact import ImpactConfig
from src.worldgen.geology.plates import PlateConfig
from src.worldgen.geology.ridge_detail import RidgeDetailConfig
from src.worldgen.geology.subduction_preference import PolarityConfig
from src.worldgen.geology.variation import TerrainVariationConfig
from src.worldgen.geology.volcanism import VolcanismConfig


@dataclass(frozen=True, slots=True)
class GeologyConfig:
    """Configuration for the complete geological process graph."""

    boundary_motion: BoundaryMotionConfig = field(default_factory=BoundaryMotionConfig)
    plates: PlateConfig = field(default_factory=PlateConfig)
    crust: CrustPartitionConfig = field(default_factory=CrustPartitionConfig)
    material_blend: MaterialBlendConfig = field(default_factory=MaterialBlendConfig)
    polarity: PolarityConfig = field(default_factory=PolarityConfig)
    density: CrustDensityConfig = field(default_factory=CrustDensityConfig)
    erodibility: ErodibilityConfig = field(default_factory=ErodibilityConfig)
    coastal: CoastalConfig = field(default_factory=CoastalConfig)
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)
    divergence: DivergenceConfig = field(default_factory=DivergenceConfig)
    fault: FaultConfig = field(default_factory=FaultConfig)
    ridge_detail: RidgeDetailConfig = field(default_factory=RidgeDetailConfig)
    volcanism: VolcanismConfig = field(default_factory=VolcanismConfig)
    impacts: ImpactConfig = field(default_factory=ImpactConfig)
    variation: TerrainVariationConfig = field(default_factory=TerrainVariationConfig)
    motion_response_scale: float = 1.0
