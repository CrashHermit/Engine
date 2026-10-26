"""Named numerical outputs of the continuous geology domain."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample


@dataclass(frozen=True, slots=True)
class GeologySample:
    """Discrete ownership and independently useful continuous geological values."""

    plate_ids: np.ndarray
    crust_region_ids: np.ndarray
    continental_mask: np.ndarray
    continental_weight: np.ndarray
    subduction_preference_strength: np.ndarray
    max_plate_weight: np.ndarray
    region_overlap: np.ndarray
    convergence: np.ndarray
    divergence: np.ndarray
    shear: np.ndarray
    coastal_elevation: np.ndarray
    volcanic_strength: np.ndarray
    volcanic_relief: np.ndarray
    convergent_relief: np.ndarray
    divergent_relief: np.ndarray
    transform_relief: np.ndarray
    shear_relief: np.ndarray
    tectonic_relief: np.ndarray
    impact_relief: np.ndarray
    terrain_variation: np.ndarray
    elevation: np.ndarray

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            getattr(self, name).setflags(write=False)


@dataclass(frozen=True, slots=True)
class GeologyBoundaryVectorSample:
    """Labeled world-oriented pair vectors with source-space support and distance."""

    query_indices: np.ndarray
    region_pairs: np.ndarray
    influence: np.ndarray
    source_plane_distance: np.ndarray
    normals: np.ndarray
    vectors: np.ndarray


@dataclass(frozen=True, slots=True)
class SourceReliefSample:
    """Coastal and tectonic source-space contributions for internal composition."""

    coastal_elevation: np.ndarray
    convergent_relief: np.ndarray
    divergent_relief: np.ndarray
    transform_relief: np.ndarray
    shear_relief: np.ndarray
    tectonic_relief: np.ndarray
    total: np.ndarray


@dataclass(frozen=True, slots=True)
class SourceReliefGradientSample:
    """Source contributions and their Cartesian gradients."""

    coastal_elevation: ScalarSample
    convergent_relief: ScalarSample
    divergent_relief: ScalarSample
    transform_relief: ScalarSample
    shear_relief: ScalarSample
    tectonic_relief: ScalarSample
    total: ScalarSample


@dataclass(frozen=True, slots=True)
class SourceReliefHessianSample:
    """Source contributions through Cartesian Hessian order."""

    coastal_elevation: ScalarHessianSample
    convergent_relief: ScalarHessianSample
    divergent_relief: ScalarHessianSample
    transform_relief: ScalarHessianSample
    shear_relief: ScalarHessianSample
    tectonic_relief: ScalarHessianSample
    total: ScalarHessianSample


@dataclass(frozen=True, slots=True)
class ElevationResult:
    """Explicit world-space contribution query; not a second world artifact."""

    coastal_elevation: np.ndarray
    volcanic_strength: np.ndarray
    volcanic_relief: np.ndarray
    convergent_relief: np.ndarray
    divergent_relief: np.ndarray
    transform_relief: np.ndarray
    shear_relief: np.ndarray
    tectonic_relief: np.ndarray
    impact_relief: np.ndarray
    terrain_variation: np.ndarray
    elevation: np.ndarray


@dataclass(frozen=True, slots=True)
class ElevationGradientResult:
    """Named continuous contributions and world-coordinate gradients."""

    coastal_elevation: ScalarSample
    volcanic_strength: ScalarSample
    volcanic_relief: ScalarSample
    convergent_relief: ScalarSample
    divergent_relief: ScalarSample
    transform_relief: ScalarSample
    shear_relief: ScalarSample
    tectonic_relief: ScalarSample
    impact_relief: ScalarSample
    terrain_variation: ScalarSample
    elevation: ScalarSample


@dataclass(frozen=True, slots=True)
class ElevationHessianResult:
    """Named continuous contributions through world-coordinate Hessians."""

    coastal_elevation: ScalarHessianSample
    volcanic_strength: ScalarHessianSample
    volcanic_relief: ScalarHessianSample
    convergent_relief: ScalarHessianSample
    divergent_relief: ScalarHessianSample
    transform_relief: ScalarHessianSample
    shear_relief: ScalarHessianSample
    tectonic_relief: ScalarHessianSample
    impact_relief: ScalarHessianSample
    terrain_variation: ScalarHessianSample
    elevation: ScalarHessianSample
