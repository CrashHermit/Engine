"""Broad tectonic relief in source coordinates."""

from dataclasses import dataclass, field, replace

import numpy as np

from src.worldgen.field.differential import (
    ScalarHessianSample,
    ScalarSample,
    compose_scalar_hessian_sample,
    multiply_scalar_hessian_samples,
    positive_power_scalar_hessian_sample,
    scale_scalar_hessian_sample,
    sum_indexed_scalar_hessian_samples,
    sum_scalar_hessian_samples,
)
from src.worldgen.field.noise import (
    NoiseConfig,
    normalized_noise,
    normalized_noise_with_hessian,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.geology.inputs import GeologySourceRefs
from src.worldgen.geometry.differential import pullback_covectors
from src.worldgen.utilities.curves import (
    saturating_response,
    saturating_response_derivative,
    saturating_response_second_derivative,
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
)


def _noise(points: np.ndarray, seed: int, frequency: float) -> np.ndarray:
    config = NoiseConfig(base_frequency=frequency, octaves=2, persistence=0.28)
    return 2 * normalized_noise(points, config, seed=seed) - 1


@dataclass(frozen=True, slots=True)
class _ProfileInput:
    sample: ScalarHessianSample

    def curve(self, value, first, second):
        s = self.sample
        return _ProfileInput(
            compose_scalar_hessian_sample(
                s, value(s.values), first(s.values), second(s.values)
            )
        )

    def __add__(self, other):
        s = self.sample
        if isinstance(other, _ProfileInput):
            return _ProfileInput(
                sum_scalar_hessian_samples((s, other.sample), len(s.values))
            )
        return _ProfileInput(
            ScalarHessianSample(s.values + other, s.gradients, s.hessians)
        )

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, _ProfileInput):
            return _ProfileInput(
                multiply_scalar_hessian_samples(self.sample, other.sample)
            )
        return _ProfileInput(scale_scalar_hessian_sample(self.sample, other))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        if isinstance(other, _ProfileInput):
            return self * _ProfileInput(
                positive_power_scalar_hessian_sample(other.sample, -1)
            )
        return self * (1 / other)

    def __abs__(self):
        # All responses of |distance| have zero slope at the origin.
        return self.curve(np.abs, np.sign, np.zeros_like)


def _step(x):
    if isinstance(x, _ProfileInput):
        return x.curve(smoothstep, smoothstep_derivative, smoothstep_second_derivative)
    return smoothstep(x)


def _bell(distance, width):
    x = distance / width
    return _step(1 - x * x)


def _tanh(x):
    if isinstance(x, _ProfileInput):

        def slope(y):
            return 1 - np.tanh(y) ** 2

        return x.curve(np.tanh, slope, lambda y: -2 * np.tanh(y) * slope(y))
    return np.tanh(x)


def _relief(x, n, f, polarity, closing, opening, signed, shear, influence):
    x = x / (1 + 0.35 * n)

    def collision(d):
        return 3300 * _bell(d - 0.085, 0.22) - 2900 * _bell(d + 0.23, 0.19)

    collision_relief = (
        f
        * closing
        * ((0.5 + 0.45 * n) * collision(x) + (0.5 - 0.45 * n) * collision(-x))
    )
    rift = (
        f
        * opening
        * (
            -3400 * _bell(x, 0.29)
            + 1800 * _bell(abs(x) - 0.10, 0.055) * _step(3 * opening)
        )
    )
    back_arc = (
        -3300
        * (1 - f)
        * closing
        * _step(2 * n + 0.4)
        * (polarity * _bell(x - 0.23, 0.15) + (1 - polarity) * _bell(-x - 0.23, 0.15))
    )
    transform = -975 * _tanh(signed) * _tanh(shear) * influence * _bell(x, 0.14)
    spreading = (
        (1 - f)
        * opening
        * (
            2900 * _bell(x, 0.22) * _step(abs(x) / 0.055)
            - 2300 * _bell(abs(x) - 0.33, 0.24)
        )
    )
    return (collision_relief + rift + back_arc + transform + spreading) * (
        1 / 6_371_000
    )


@dataclass(frozen=True, slots=True)
class RegionalTectonicsField:
    """Wide, signed relief in planet-radius fractions at source coordinates."""

    sources: GeologySourceRefs
    seed: int
    response_scale: float
    _overlap: RegionOverlapField = field(init=False, repr=False)

    def __post_init__(self) -> None:
        regions = self.sources.plate_influence
        config = replace(
            regions.config,
            transition_half_width=9 * regions.config.transition_half_width,
        )
        object.__setattr__(
            self,
            "_overlap",
            replace(self.sources.overlap, regions=replace(regions, config=config)),
        )

    def sample_source(self, positions: np.ndarray) -> np.ndarray:
        """Return regional relief as a fraction of the planet radius."""
        q = np.asarray(positions, dtype=np.float64)
        if not len(q):
            return np.empty(0, dtype=np.float64)
        overlap = self._overlap.sample(q)
        motion = self.sources.motion.sample_from_overlap(q, overlap)
        k, x = motion.query_indices, motion.plane_distance
        if not len(k):
            return np.zeros(len(q))
        context = self.sources.context.sample_pairs(q, motion)
        f, polarity = context.continental_blend, context.b_overrides_weight
        n = _noise(q[k] - x[:, None] * overlap.normals, self.seed + 901, 3.5)
        closing = (
            saturating_response(motion.convergence, self.response_scale)
            * motion.influence
        )
        opening = (
            saturating_response(motion.divergence, self.response_scale)
            * motion.influence
        )
        height = _relief(
            x,
            n,
            f,
            polarity,
            closing,
            opening,
            motion.opening,
            motion.shear,
            motion.influence,
        )
        return np.bincount(k, height, minlength=len(q))

    def sample_source_gradient(self, positions: np.ndarray) -> ScalarSample:
        result = self.sample_source_hessian(positions)
        return ScalarSample(result.values, result.gradients)

    def sample_source_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        q = np.asarray(positions, dtype=np.float64)
        regions, gradients, hessians = self._overlap.regions.sample_with_hessian(q)
        overlap = self._overlap.sample_from_regions_with_hessian(
            regions, gradients, hessians
        )
        motion = self.sources.motion.sample_from_regions_with_hessian(
            q, regions, gradients, hessians, overlap_sample=overlap
        )
        k = motion.query_indices
        if not len(k):
            return sum_scalar_hessian_samples((), len(q))
        context = self.sources.context.sample_pairs_with_hessian(q, motion)
        normals = overlap.sample.normals
        projected = q[k] - motion.plane_distance.values[:, None] * normals
        projector = np.eye(3) - normals[:, :, None] * normals[:, None, :]
        s = normalized_noise_with_hessian(
            projected,
            NoiseConfig(base_frequency=3.5, octaves=2, persistence=0.28),
            seed=self.seed + 901,
        )
        n = _ProfileInput(
            ScalarHessianSample(
                2 * s.values - 1,
                2 * pullback_covectors(s.gradients, projector),
                2 * np.einsum("nia,nij,njb->nab", projector, s.hessians, projector),
            )
        )
        influence = _ProfileInput(motion.influence)

        def response(sample):
            scale = self.response_scale
            return influence * _ProfileInput(sample).curve(
                lambda x: saturating_response(x, scale),
                lambda x: saturating_response_derivative(x, scale),
                lambda x: saturating_response_second_derivative(x, scale),
            )

        height = _relief(
            _ProfileInput(motion.plane_distance),
            n,
            _ProfileInput(context.continental_blend),
            _ProfileInput(context.b_overrides_weight),
            response(motion.convergence),
            response(motion.divergence),
            _ProfileInput(motion.opening),
            _ProfileInput(motion.shear),
            influence,
        )
        return sum_indexed_scalar_hessian_samples(k, height.sample, len(q))
