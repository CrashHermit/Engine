"""Continuous crust-material influence sampled from regional memberships."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.region_influence import (
    RegionInfluenceField,
    RegionInfluenceSample,
)
from src.worldgen.geology.crust import CrustField
from src.worldgen.field.protocols import CoordinateField
from src.worldgen.geometry.differential import (
    pullback_covectors,
    pullback_scalar_hessians,
)
from src.worldgen.utilities.curves import (
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
)


@dataclass(frozen=True, slots=True)
class MaterialBlendConfig:
    """Continental influence interval that blends geological profile families."""

    midpoint: float = 0.5
    transition_width: float = 0.2


@dataclass(frozen=True, slots=True)
class CrustInfluenceSample:
    """Smooth continental membership and its complementary oceanic influence."""

    continental_weight: np.ndarray

    @property
    def oceanic_weight(self) -> np.ndarray:
        """Return the complementary read-only oceanic membership."""
        weight = 1.0 - self.continental_weight
        weight.setflags(write=False)
        return weight


@dataclass(frozen=True, slots=True)
class CrustInfluenceField:
    """Derive continuous material values from labeled regional membership."""

    crust: CrustField
    regions: RegionInfluenceField

    def sample(self, positions: np.ndarray) -> CrustInfluenceSample:
        """Sample material influence at arbitrary Cartesian positions."""
        query_points = np.asarray(positions, dtype=np.float64)
        return self.sample_from_regions(self.regions.sample(query_points))

    def sample_from_regions(
        self, sample: RegionInfluenceSample
    ) -> CrustInfluenceSample:
        """Reuse regional weights to derive scalar crust-material influence."""
        continental_weight = sample.weights @ self.crust.continental_regions.astype(
            np.float64
        )
        continental_weight.setflags(write=False)
        return CrustInfluenceSample(continental_weight)

    def sample_with_gradient(
        self, positions: np.ndarray
    ) -> tuple[CrustInfluenceSample, np.ndarray]:
        regions, gradients = self.regions.sample_with_gradient(positions)
        return self.sample_from_regions_with_gradient(regions, gradients)

    def sample_from_regions_with_gradient(
        self, regions: RegionInfluenceSample, gradients: np.ndarray
    ) -> tuple[CrustInfluenceSample, np.ndarray]:
        sample = self.sample_from_regions(regions)
        result = np.einsum(
            "nri,r->ni", gradients, self.crust.continental_regions.astype(np.float64)
        )
        result.setflags(write=False)
        return sample, result

    def sample_with_hessian(
        self, positions: np.ndarray
    ) -> tuple[CrustInfluenceSample, np.ndarray, np.ndarray]:
        regions, gradients, hessians = self.regions.sample_with_hessian(positions)
        return self.sample_from_regions_with_hessian(regions, gradients, hessians)

    def sample_from_regions_with_hessian(
        self,
        regions: RegionInfluenceSample,
        gradients: np.ndarray,
        hessians: np.ndarray,
    ) -> tuple[CrustInfluenceSample, np.ndarray, np.ndarray]:
        sample = self.sample_from_regions(regions)
        labels = self.crust.continental_regions.astype(np.float64)
        result_gradients = np.einsum("nri,r->ni", gradients, labels)
        result_hessians = np.einsum("nrij,r->nij", hessians, labels)
        result_gradients.setflags(write=False)
        result_hessians.setflags(write=False)
        return sample, result_gradients, result_hessians


@dataclass(frozen=True, slots=True)
class ContinentalWeightField:
    """Scalar view of the continuous continental material influence."""

    material: CrustInfluenceField

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.material.sample(positions).continental_weight

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        sample, gradients = self.material.sample_with_gradient(positions)
        return ScalarSample(sample.continental_weight, gradients)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        sample, gradients, hessians = self.material.sample_with_hessian(positions)
        return ScalarHessianSample(sample.continental_weight, gradients, hessians)


def continental_response_weight(
    continental_weight: np.ndarray,
    config: MaterialBlendConfig = MaterialBlendConfig(),
) -> np.ndarray:
    """Map continental influence to a clamped, smooth response blend."""
    weight = smoothstep(
        (np.asarray(continental_weight, dtype=np.float64) - config.midpoint)
        / config.transition_width
        + 0.5
    )
    weight.setflags(write=False)
    return weight


def continental_response_derivative(
    continental_weight: np.ndarray,
    config: MaterialBlendConfig = MaterialBlendConfig(),
) -> np.ndarray:
    """Return the derivative of continental response by input weight."""
    parameter = (
        np.asarray(continental_weight, dtype=np.float64) - config.midpoint
    ) / config.transition_width + 0.5
    result = smoothstep_derivative(parameter) / config.transition_width
    result.setflags(write=False)
    return result


def continental_response_second_derivative(
    continental_weight: np.ndarray,
    config: MaterialBlendConfig = MaterialBlendConfig(),
) -> np.ndarray:
    """Return response curvature by continental influence."""
    parameter = (
        np.asarray(continental_weight, dtype=np.float64) - config.midpoint
    ) / config.transition_width + 0.5
    result = smoothstep_second_derivative(parameter) / config.transition_width**2
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class WorldMaterialField:
    """World-coordinate view of source-space crust material influence."""

    source: CrustInfluenceField
    transform: CoordinateField

    def sample(self, positions: np.ndarray) -> CrustInfluenceSample:
        points = np.asarray(positions, dtype=np.float64)
        if len(points) == 0:
            values = np.empty(0, dtype=np.float64)
            values.setflags(write=False)
            return CrustInfluenceSample(values)
        return self.source.sample(self.transform.sample(points))

    def sample_with_gradient(
        self, positions: np.ndarray
    ) -> tuple[CrustInfluenceSample, np.ndarray]:
        points = np.asarray(positions, dtype=np.float64)
        if len(points) == 0:
            gradients = np.empty((0, 3), dtype=np.float64)
            gradients.setflags(write=False)
            return self.sample(points), gradients
        transformed = self.transform.sample_with_jacobian(points)
        sample, gradients = self.source.sample_with_gradient(transformed.values)
        return sample, pullback_covectors(gradients, transformed.jacobians)

    def sample_with_hessian(
        self, positions: np.ndarray
    ) -> tuple[CrustInfluenceSample, np.ndarray, np.ndarray]:
        points = np.asarray(positions, dtype=np.float64)
        if len(points) == 0:
            gradients = np.empty((0, 3), dtype=np.float64)
            hessians = np.empty((0, 3, 3), dtype=np.float64)
            gradients.setflags(write=False)
            hessians.setflags(write=False)
            return self.sample(points), gradients, hessians
        transformed = self.transform.sample_with_hessian(points)
        sample, gradients, hessians = self.source.sample_with_hessian(
            transformed.values
        )
        world_gradients = pullback_covectors(gradients, transformed.jacobians)
        world_hessians = pullback_scalar_hessians(
            gradients, hessians, transformed.jacobians, transformed.hessians
        )
        return sample, world_gradients, world_hessians
