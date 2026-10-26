"""Continuous coastal relief driven by regional material influence."""

from dataclasses import dataclass, field

import numpy as np

from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    compose_scalar_hessian_sample,
    multiply_scalar_hessian_samples,
    positive_power_scalar_hessian_sample,
    scale_scalar_hessian_sample,
    sum_scalar_hessian_samples,
)
from src.worldgen.field.noise import (
    noise_multiplier,
    noise_multiplier_with_gradient,
    noise_multiplier_with_hessian,
)
from src.worldgen.field.protocols import ScalarField
from src.worldgen.utilities.curves import (
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
)


def _constant_sample(values: np.ndarray | float, count: int) -> ScalarHessianSample:
    values = np.broadcast_to(np.asarray(values, dtype=np.float64), (count,)).copy()
    return ScalarHessianSample(
        values,
        np.zeros((count, 3), dtype=np.float64),
        np.zeros((count, 3, 3), dtype=np.float64),
    )


def _smoothstep_sample(sample: ScalarHessianSample) -> ScalarHessianSample:
    return compose_scalar_hessian_sample(
        sample,
        smoothstep(sample.values),
        smoothstep_derivative(sample.values),
        smoothstep_second_derivative(sample.values),
    )


@dataclass(frozen=True, slots=True)
class CoastalSpanConfig:
    """Dimensionless coastal span and independent procedural modulation."""

    influence_span: float
    variation_strength: float = 0.3
    noise_frequency: float = 1.0


@dataclass(frozen=True, slots=True)
class CoastalConfig:
    """Coastal relief heights and density responses as percentages of radius."""

    coastline_weight: float = 0.65
    inland: CoastalSpanConfig = field(default_factory=lambda: CoastalSpanConfig(0.2))
    shelf: CoastalSpanConfig = field(default_factory=lambda: CoastalSpanConfig(0.15))
    slope: CoastalSpanConfig = field(default_factory=lambda: CoastalSpanConfig(0.25))
    interior_height_percent: float = 0.0094
    shelf_depth_percent: float = 0.0031
    # About 4 km at the reference radius; separate from trench relief.
    basin_depth_percent: float = 0.0628
    continental_buoyancy_percent: float = 0.0157
    oceanic_buoyancy_percent: float = 0.0314


def coastal_height_profile(
    margin_distance: np.ndarray,
    *,
    inland_width: np.ndarray,
    shelf_width: np.ndarray,
    slope_width: np.ndarray,
    interior_height: np.ndarray | float,
    shelf_depth: np.ndarray | float,
    basin_depth: np.ndarray | float,
) -> np.ndarray:
    """Return relief from a material-influence coordinate and profile widths."""
    distance = shelf_width - margin_distance
    inland = smoothstep((distance + inland_width) / inland_width)
    shelf = smoothstep(distance / shelf_width)
    slope = smoothstep((distance - shelf_width) / slope_width)
    return (
        interior_height * (1.0 - inland)
        - shelf_depth * shelf
        - (basin_depth - shelf_depth) * slope
    )


def coastal_height_profile_with_partials(
    margin_distance: np.ndarray,
    *,
    inland_width: np.ndarray,
    shelf_width: np.ndarray,
    slope_width: np.ndarray,
    interior_height: np.ndarray | float,
    shelf_depth: np.ndarray | float,
    basin_depth: np.ndarray | float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return coastal relief and partials by its seven independent inputs."""
    distance = shelf_width - margin_distance
    inland_input = (distance + inland_width) / inland_width
    shelf_input = distance / shelf_width
    slope_input = (distance - shelf_width) / slope_width
    inland = smoothstep(inland_input)
    shelf = smoothstep(shelf_input)
    slope = smoothstep(slope_input)
    inland_slope = smoothstep_derivative(inland_input)
    shelf_slope = smoothstep_derivative(shelf_input)
    slope_slope = smoothstep_derivative(slope_input)
    value = (
        interior_height * (1.0 - inland)
        - shelf_depth * shelf
        - (basin_depth - shelf_depth) * slope
    )
    d_margin = (
        interior_height * inland_slope / inland_width
        + shelf_depth * shelf_slope / shelf_width
        + (basin_depth - shelf_depth) * slope_slope / slope_width
    )
    d_inland_width = interior_height * inland_slope * distance / inland_width**2
    d_shelf_width = (
        -interior_height * inland_slope / inland_width
        - shelf_depth * shelf_slope * margin_distance / shelf_width**2
    )
    d_slope_width = (
        -(basin_depth - shelf_depth) * slope_slope * margin_distance / slope_width**2
    )
    d_interior_height = 1.0 - inland
    d_shelf_depth = slope - shelf
    d_basin_depth = -slope
    return (
        value,
        d_margin,
        d_inland_width,
        d_shelf_width,
        d_slope_width,
        d_interior_height,
        d_shelf_depth,
        d_basin_depth,
    )


def coastal_height_profile_with_hessian(
    margin_distance: ScalarHessianSample,
    *,
    inland_width: ScalarHessianSample,
    shelf_width: ScalarHessianSample,
    slope_width: ScalarHessianSample,
    interior_height: ScalarHessianSample,
    shelf_depth: ScalarHessianSample,
    basin_depth: ScalarHessianSample,
) -> ScalarHessianSample:
    """Compose the coastal profile from scalar fields through Hessian order."""
    count = len(margin_distance.values)
    distance = sum_scalar_hessian_samples(
        (shelf_width, scale_scalar_hessian_sample(margin_distance, -1.0)), count
    )
    inland_input = multiply_scalar_hessian_samples(
        sum_scalar_hessian_samples((distance, inland_width), count),
        positive_power_scalar_hessian_sample(inland_width, -1.0),
    )
    shelf_input = multiply_scalar_hessian_samples(
        distance, positive_power_scalar_hessian_sample(shelf_width, -1.0)
    )
    slope_input = multiply_scalar_hessian_samples(
        sum_scalar_hessian_samples(
            (distance, scale_scalar_hessian_sample(shelf_width, -1.0)), count
        ),
        positive_power_scalar_hessian_sample(slope_width, -1.0),
    )

    inland = _smoothstep_sample(inland_input)
    shelf = _smoothstep_sample(shelf_input)
    slope = _smoothstep_sample(slope_input)
    one = _constant_sample(1.0, count)
    basin_minus_shelf = sum_scalar_hessian_samples(
        (basin_depth, scale_scalar_hessian_sample(shelf_depth, -1.0)), count
    )
    return sum_scalar_hessian_samples(
        (
            multiply_scalar_hessian_samples(
                interior_height,
                sum_scalar_hessian_samples(
                    (one, scale_scalar_hessian_sample(inland, -1.0)), count
                ),
            ),
            scale_scalar_hessian_sample(
                multiply_scalar_hessian_samples(shelf_depth, shelf), -1.0
            ),
            scale_scalar_hessian_sample(
                multiply_scalar_hessian_samples(basin_minus_shelf, slope), -1.0
            ),
        ),
        count,
    )


@dataclass(frozen=True, slots=True)
class CoastalSample:
    """Continental influence and its sampled coastal elevation."""

    continental_weight: np.ndarray
    elevation: np.ndarray


@dataclass(frozen=True, slots=True)
class CoastalField:
    """Evaluate coastal relief from continuous material and density fields."""

    continental_weight: ScalarField
    density_anomaly: ScalarField
    influence_span_noise_seeds: tuple[int, int, int]
    config: CoastalConfig = CoastalConfig()

    def sample(self, positions: np.ndarray) -> np.ndarray:
        """Sample only coastal relief."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            empty = np.empty(0, dtype=np.float64)
            empty.setflags(write=False)
            return empty
        weight = self.continental_weight.sample(query)
        return self.sample_from_weight(query, weight)

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        """Sample coastal relief and its full Cartesian derivative."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            return ScalarSample(
                np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
            )
        return self.sample_from_weight_with_gradient(
            query, self.continental_weight.sample_with_gradient(query)
        )

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        """Sample coastal relief and its full Cartesian Hessian."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            return _constant_sample(0.0, 0)
        return self.sample_from_weight_with_hessian(
            query, self.continental_weight.sample_with_hessian(query)
        )

    def sample_from_weight_with_gradient(
        self, positions: np.ndarray, continental_weight: ScalarSample
    ) -> ScalarSample:
        """Evaluate coastal elevation derivatives from sampled material influence."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            return ScalarSample(
                np.empty(0, dtype=np.float64), np.empty((0, 3), dtype=np.float64)
            )
        density = self.density_anomaly.sample_with_gradient(query)
        profiles = []
        for span_config, seed in zip(
            (self.config.inland, self.config.shelf, self.config.slope),
            self.influence_span_noise_seeds,
            strict=True,
        ):
            noise = noise_multiplier_with_gradient(
                query,
                seed=seed,
                frequency=span_config.noise_frequency,
                strength=span_config.variation_strength,
            )
            profiles.append(
                ScalarSample(
                    span_config.influence_span * noise.values,
                    span_config.influence_span * noise.gradients,
                )
            )
        inland, shelf, slope = profiles
        weight_gradient = continental_weight.gradients
        margin_distance = (
            continental_weight.values - self.config.coastline_weight + shelf.values
        )
        interior = (
            self.config.interior_height_percent
            - self.config.continental_buoyancy_percent * density.values
        ) / 100.0
        interior_gradient = (
            -(self.config.continental_buoyancy_percent / 100.0) * density.gradients
        )
        basin = (
            self.config.basin_depth_percent
            + self.config.oceanic_buoyancy_percent * density.values
        ) / 100.0
        basin_gradient = (
            self.config.oceanic_buoyancy_percent / 100.0
        ) * density.gradients
        (
            elevation_values,
            d_margin,
            d_inland_width,
            d_shelf_width,
            d_slope_width,
            d_interior_height,
            _,
            d_basin_depth,
        ) = coastal_height_profile_with_partials(
            margin_distance,
            inland_width=inland.values,
            shelf_width=shelf.values,
            slope_width=slope.values,
            interior_height=interior,
            shelf_depth=self.config.shelf_depth_percent / 100.0,
            basin_depth=basin,
        )
        gradient = (
            d_margin[:, None] * (weight_gradient + shelf.gradients)
            + d_inland_width[:, None] * inland.gradients
            + d_shelf_width[:, None] * shelf.gradients
            + d_slope_width[:, None] * slope.gradients
            + d_interior_height[:, None] * interior_gradient
            + d_basin_depth[:, None] * basin_gradient
        )
        return ScalarSample(np.asarray(elevation_values, dtype=np.float64), gradient)

    def sample_from_weight_with_hessian(
        self, positions: np.ndarray, continental_weight: ScalarHessianSample
    ) -> ScalarHessianSample:
        """Evaluate coastal relief derivatives using sampled material influence."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            return _constant_sample(0.0, 0)
        count = len(query)
        density = self.density_anomaly.sample_with_hessian(query)
        spans = []
        for span_config, seed in zip(
            (self.config.inland, self.config.shelf, self.config.slope),
            self.influence_span_noise_seeds,
            strict=True,
        ):
            noise = noise_multiplier_with_hessian(
                query,
                seed=seed,
                frequency=span_config.noise_frequency,
                strength=span_config.variation_strength,
            )
            spans.append(scale_scalar_hessian_sample(noise, span_config.influence_span))
        inland, shelf, slope = spans
        margin = sum_scalar_hessian_samples(
            (
                continental_weight,
                _constant_sample(-self.config.coastline_weight, count),
                shelf,
            ),
            count,
        )
        interior = sum_scalar_hessian_samples(
            (
                _constant_sample(self.config.interior_height_percent / 100.0, count),
                scale_scalar_hessian_sample(
                    density, -self.config.continental_buoyancy_percent / 100.0
                ),
            ),
            count,
        )
        basin = sum_scalar_hessian_samples(
            (
                _constant_sample(self.config.basin_depth_percent / 100.0, count),
                scale_scalar_hessian_sample(
                    density, self.config.oceanic_buoyancy_percent / 100.0
                ),
            ),
            count,
        )
        return coastal_height_profile_with_hessian(
            margin,
            inland_width=inland,
            shelf_width=shelf,
            slope_width=slope,
            interior_height=interior,
            shelf_depth=_constant_sample(
                self.config.shelf_depth_percent / 100.0, count
            ),
            basin_depth=basin,
        )

    def sample_from_weight(
        self, positions: np.ndarray, continental_weight: np.ndarray
    ) -> np.ndarray:
        """Evaluate coastal relief using a previously sampled material weight."""
        query = np.asarray(positions, dtype=np.float64)
        if len(query) == 0:
            empty = np.empty(0, dtype=np.float64)
            empty.setflags(write=False)
            return empty
        density_anomaly = self.density_anomaly.sample(query)
        inland_span = self.config.inland.influence_span * noise_multiplier(
            query,
            seed=self.influence_span_noise_seeds[0],
            frequency=self.config.inland.noise_frequency,
            strength=self.config.inland.variation_strength,
        )
        shelf_span = self.config.shelf.influence_span * noise_multiplier(
            query,
            seed=self.influence_span_noise_seeds[1],
            frequency=self.config.shelf.noise_frequency,
            strength=self.config.shelf.variation_strength,
        )
        slope_span = self.config.slope.influence_span * noise_multiplier(
            query,
            seed=self.influence_span_noise_seeds[2],
            frequency=self.config.slope.noise_frequency,
            strength=self.config.slope.variation_strength,
        )
        interior_height = (
            self.config.interior_height_percent
            - self.config.continental_buoyancy_percent * density_anomaly
        ) / 100.0
        basin_depth = (
            self.config.basin_depth_percent
            + self.config.oceanic_buoyancy_percent * density_anomaly
        ) / 100.0
        elevation = np.asarray(
            coastal_height_profile(
                continental_weight - self.config.coastline_weight + shelf_span,
                inland_width=inland_span,
                shelf_width=shelf_span,
                slope_width=slope_span,
                interior_height=interior_height,
                shelf_depth=self.config.shelf_depth_percent / 100.0,
                basin_depth=basin_depth,
            ),
            dtype=np.float64,
        )
        elevation.setflags(write=False)
        return elevation

    def sample_components(self, positions: np.ndarray) -> CoastalSample:
        """Sample material influence, modulated spans, density response, and relief."""
        query_points = np.asarray(positions, dtype=np.float64)
        if len(query_points) == 0:
            return self.sample_components_from_weight(
                query_points, np.empty(0, dtype=np.float64)
            )
        continental_weight = self.continental_weight.sample(query_points)
        return self.sample_components_from_weight(query_points, continental_weight)

    def sample_components_from_weight(
        self, positions: np.ndarray, continental_weight: np.ndarray
    ) -> CoastalSample:
        """Evaluate named coastal components using sampled material influence."""
        query = np.asarray(positions, dtype=np.float64)
        weight = np.array(continental_weight, dtype=np.float64, copy=True)
        elevation = self.sample_from_weight(query, weight)
        weight.setflags(write=False)
        return CoastalSample(weight, elevation)
