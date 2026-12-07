"""Public geological fields and their shared continuous query composition."""

from dataclasses import dataclass, field, fields

import numpy as np

from src.worldgen.field.compose import (
    InverseCoordinateField,
    PushforwardVectorField,
    ReparameterizedVectorField,
    WarpedScalarField,
)
from src.worldgen.field.differential import ScalarSample, ScalarHessianSample
from src.worldgen.field.interaction import (
    BoundaryInteractionField,
    ConvergenceField,
    DivergenceField,
    ShearField,
)
from src.worldgen.field.motion import RegionRotationField
from src.worldgen.field.protocols import InvertibleCoordinateField
from src.worldgen.field.regions import WarpedVoronoiField
from src.worldgen.geology import elevation as _elevation
from src.worldgen.geology.config import GeologyConfig
from src.worldgen.geology.crust_base import CrustBaseField
from src.worldgen.geology.regional_tectonics import RegionalTectonicsField
from src.worldgen.geology.crust import WorldCrustField
from src.worldgen.geology.material import ContinentalWeightField, WorldMaterialField
from src.worldgen.geology.density import CrustDensityField
from src.worldgen.geology.erodibility import ErodibilityField
from src.worldgen.geology.inputs import GeologySourceRefs, _prepare_inputs
from src.worldgen.geology.model import (
    GeologySample,
    GeologyBoundaryVectorSample,
    ElevationResult,
    ElevationGradientResult,
    ElevationHessianResult,
)
from src.worldgen.geology.ridge_detail import RidgeDetailField
from src.worldgen.geology.volcanism import VolcanicField, VolcanicReliefField
from src.worldgen.geology.impact import ImpactField
from src.worldgen.geology.variation import TerrainVariationField


@dataclass(frozen=True, slots=True)
class _GeologyProcesses:
    """One immutable construction graph shared by the domain and its scalar views."""

    sources: GeologySourceRefs
    interaction: BoundaryInteractionField
    coastal: CrustBaseField
    regional: RegionalTectonicsField
    ridge_detail: RidgeDetailField | None
    volcanism: VolcanicField
    impact: ImpactField
    variation: TerrainVariationField
    density: CrustDensityField
    erodibility: ErodibilityField
    rotations: RegionRotationField
    config: GeologyConfig


@dataclass(frozen=True, slots=True)
class ElevationField:
    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _elevation._sample_elevation(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _elevation._sample_elevation_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _elevation._sample_elevation_with_hessian(self.processes, positions)

    def sample_components(self, positions: np.ndarray) -> ElevationResult:
        return _elevation._sample_elevation_components(self.processes, positions)

    def sample_components_with_gradient(
        self, positions: np.ndarray
    ) -> ElevationGradientResult:
        return _elevation._sample_elevation_components_with_gradient(
            self.processes, positions
        )

    def sample_components_with_hessian(
        self, positions: np.ndarray
    ) -> ElevationHessianResult:
        return _elevation._sample_elevation_components_with_hessian(
            self.processes, positions
        )


@dataclass(frozen=True, slots=True)
class ConvergentReliefField:
    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _elevation._sample_convergent(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _elevation._sample_convergent_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _elevation._sample_convergent_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class DivergentReliefField:
    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _elevation._sample_divergent(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _elevation._sample_divergent_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _elevation._sample_divergent_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class TransformReliefField:
    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _elevation._sample_transform(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _elevation._sample_transform_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _elevation._sample_transform_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class ShearReliefField:
    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _elevation._sample_shear(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _elevation._sample_shear_with_gradient(self.processes, positions)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _elevation._sample_shear_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class TectonicTotalField:
    processes: _GeologyProcesses

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return _elevation._sample_tectonic_total(self.processes, positions)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return _elevation._sample_tectonic_total_with_gradient(
            self.processes, positions
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return _elevation._sample_tectonic_total_with_hessian(self.processes, positions)


@dataclass(frozen=True, slots=True)
class GeologyField:
    """Configured independent geological fields and explicit grouped value sampling.

    Ordinary queries use world Cartesian coordinates. Source processes remain
    private; material-only and interaction-only queries never evaluate relief.
    """

    _processes: _GeologyProcesses
    plate_regions: WarpedVoronoiField = field(init=False)
    crust_regions: WarpedVoronoiField = field(init=False)
    crust: WorldCrustField = field(init=False)
    material: WorldMaterialField = field(init=False)
    continental_weight: WarpedScalarField = field(init=False)
    density: WarpedScalarField = field(init=False)
    erodibility: WarpedScalarField = field(init=False)
    convergence: WarpedScalarField = field(init=False)
    divergence: WarpedScalarField = field(init=False)
    shear: WarpedScalarField = field(init=False)
    coastal_elevation: WarpedScalarField = field(init=False)
    region_velocity: ReparameterizedVectorField = field(init=False)
    subduction_preference: ReparameterizedVectorField = field(init=False)
    volcanism: VolcanicField = field(init=False)
    volcanic_relief: VolcanicReliefField = field(init=False)
    impact_relief: ImpactField = field(init=False)
    terrain_variation: TerrainVariationField = field(init=False)
    convergent_relief: ConvergentReliefField = field(init=False)
    divergent_relief: DivergentReliefField = field(init=False)
    transform_relief: TransformReliefField = field(init=False)
    shear_relief: ShearReliefField = field(init=False)
    tectonic_relief: TectonicTotalField = field(init=False)
    elevation: ElevationField = field(init=False)

    def __post_init__(self) -> None:
        processes = self._processes
        refs = processes.sources
        warp = refs.warp
        object.__setattr__(
            self,
            "plate_regions",
            WarpedVoronoiField(warp, refs.plate_influence.partition),
        )
        object.__setattr__(
            self,
            "crust_regions",
            WarpedVoronoiField(warp, refs.material.crust.partition),
        )
        object.__setattr__(self, "crust", WorldCrustField(refs.material.crust, warp))
        object.__setattr__(self, "material", WorldMaterialField(refs.material, warp))
        for name, source in (
            ("continental_weight", ContinentalWeightField(refs.material)),
            ("density", processes.density),
            ("erodibility", processes.erodibility),
            ("coastal_elevation", processes.coastal),
            ("convergence", ConvergenceField(processes.interaction)),
            ("divergence", DivergenceField(processes.interaction)),
            ("shear", ShearField(processes.interaction)),
        ):
            object.__setattr__(self, name, WarpedScalarField(source, warp))
        object.__setattr__(
            self,
            "region_velocity",
            ReparameterizedVectorField(
                warp,
                PushforwardVectorField(
                    InverseCoordinateField(warp), processes.rotations
                ),
            ),
        )
        object.__setattr__(
            self,
            "subduction_preference",
            ReparameterizedVectorField(
                warp,
                PushforwardVectorField(InverseCoordinateField(warp), refs.preference),
            ),
        )
        object.__setattr__(self, "volcanism", processes.volcanism)
        object.__setattr__(
            self, "volcanic_relief", VolcanicReliefField(processes.volcanism)
        )
        object.__setattr__(self, "impact_relief", processes.impact)
        object.__setattr__(self, "terrain_variation", processes.variation)
        object.__setattr__(self, "convergent_relief", ConvergentReliefField(processes))
        object.__setattr__(self, "divergent_relief", DivergentReliefField(processes))
        object.__setattr__(self, "transform_relief", TransformReliefField(processes))
        object.__setattr__(self, "shear_relief", ShearReliefField(processes))
        object.__setattr__(self, "tectonic_relief", TectonicTotalField(processes))
        object.__setattr__(self, "elevation", ElevationField(processes))

    @property
    def config(self) -> GeologyConfig:
        return self._processes.config

    @property
    def warp(self) -> InvertibleCoordinateField:
        return self._processes.sources.warp

    def sample(self, positions: np.ndarray) -> GeologySample:
        """Evaluate all named values, sharing preparation once per bounded block."""
        points = np.asarray(positions, dtype=np.float64)
        arrays = {
            item.name: np.empty(
                len(points),
                dtype=(
                    np.int64
                    if item.name in ("plate_ids", "crust_region_ids")
                    else np.bool_
                    if item.name == "continental_mask"
                    else np.float64
                ),
            )
            for item in fields(GeologySample)
        }
        processes = self._processes
        for start in range(0, len(points), 1024):
            stop = min(start + 1024, len(points))
            block = points[start:stop]
            source_positions = self.warp.sample(block)
            prepared = _prepare_inputs(processes.sources, source_positions)
            elevation = _elevation._sample_elevation_components(
                processes, block, source_positions=source_positions, prepared=prepared
            )
            interaction = processes.interaction.sample_from_motion(
                len(block), prepared.motion
            )
            crust_ids = prepared.crust_regions.voronoi.owner_seed_id
            diagnostics = {
                "plate_ids": prepared.plate_regions.voronoi.owner_seed_id,
                "crust_region_ids": crust_ids,
                "continental_mask": processes.sources.material.crust.continental_regions[
                    crust_ids
                ],
                "continental_weight": prepared.material.continental_weight,
                "subduction_preference_strength": np.linalg.norm(
                    prepared.preference_vectors, axis=1
                ),
                "max_plate_weight": np.max(prepared.plate_regions.weights, axis=1),
                "region_overlap": np.bincount(
                    prepared.motion.query_indices,
                    weights=prepared.motion.influence,
                    minlength=len(block),
                ).astype(np.float64, copy=False),
                "convergence": interaction.convergence,
                "divergence": interaction.divergence,
                "shear": interaction.shear,
            }
            for name, values in diagnostics.items():
                arrays[name][start:stop] = values
            for item in fields(elevation):
                arrays[item.name][start:stop] = getattr(elevation, item.name)
        return GeologySample(**arrays)

    def sample_boundary_vectors(
        self, positions: np.ndarray
    ) -> GeologyBoundaryVectorSample:
        """Inspect the same labeled transported pairs used by response evaluation."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            indices = np.empty(0, dtype=np.int64)
            pairs = np.empty((0, 2), dtype=np.int64)
            values = np.empty(0, dtype=np.float64)
            normals = np.empty((0, 3), dtype=np.float64)
            vectors = np.empty((0, 2, 3), dtype=np.float64)
            for array in (indices, pairs, values, normals, vectors):
                array.setflags(write=False)
            return GeologyBoundaryVectorSample(
                indices, pairs, values, values, normals, vectors
            )
        source = self.warp.sample(query)
        transported = self._processes.sources.motion.vectors.sample(source)
        return GeologyBoundaryVectorSample(
            transported.query_indices,
            transported.region_pairs,
            transported.influence,
            transported.plane_distance,
            transported.normals,
            transported.vectors,
        )
