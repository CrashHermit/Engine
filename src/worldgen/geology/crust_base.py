"""Material-driven crust base in reference-radius fractions."""

from dataclasses import dataclass
from typing import Literal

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
    NoiseConfig,
    normalized_noise,
    normalized_noise_with_hessian,
)
from src.worldgen.field.protocols import ScalarField
from src.worldgen.utilities.curves import (
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
)


def _noise(points: np.ndarray, seed: int, frequency: float, octaves: int = 2):
    config = NoiseConfig(base_frequency=frequency, octaves=octaves, persistence=0.28)
    return 2 * normalized_noise(points, config, seed=seed) - 1


@dataclass(frozen=True, slots=True)
class CrustBaseField:
    """Replace coastal elevation with a thickness or shelf-shaped base."""

    continental_weight: ScalarField
    seed: int
    profile: Literal["thickness", "shelf"] = "shelf"

    def sample(self, positions: np.ndarray) -> np.ndarray:
        return self.sample_from_weight(
            positions, self.continental_weight.sample(positions)
        )

    def sample_from_weight(self, q: np.ndarray, w: np.ndarray) -> np.ndarray:
        values = self._values(q, w)
        values.setflags(write=False)
        return values

    def _values(self, q: np.ndarray, w: np.ndarray) -> np.ndarray:
        if not len(q):
            return np.empty(0)
        if self.profile == "thickness":
            continental = 6500 * _noise(q, self.seed + 401, 2.1)
            oceanic = 2600 * _noise(q, self.seed + 633, 0.85, 1)
            oceanic += 400 * _noise(q, self.seed + 403, 1.25)
            # Convert thickness anomalies to buoyant relief without moving the reference depths.
            return (
                w * (800 + 0.16 * continental) + (1 - w) * (-3800 + 0.13 * oceanic)
            ) / 6_371_000
        deep = -4500 + 550 * _noise(q, self.seed + 600, 0.78, 1)
        land = 950 + 450 * _noise(q, self.seed + 601, 2.05)
        center = 0.56 + 0.11 * _noise(q, self.seed + 602, 2.25)
        width = 0.32 + 0.29 * _noise(q, self.seed + 603, 2.15, 1)
        depth = 180 + 115 * _noise(q, self.seed + 604, 2.8)
        lo, hi = center - width / 2, center + width / 2
        return (
            deep
            + (-depth - deep) * smoothstep(w / lo)
            + depth * smoothstep((w - lo) / (center - lo))
            + 250 * smoothstep((w - center) / (hi - center))
            + (land - 250) * smoothstep((w - hi) / (1 - hi))
        ) / 6_371_000

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        return self.sample_from_weight_with_gradient(
            positions, self.continental_weight.sample_with_gradient(positions)
        )

    def sample_from_weight_with_gradient(
        self, positions: np.ndarray, weight: ScalarSample
    ) -> ScalarSample:
        w = ScalarHessianSample(
            weight.values, weight.gradients, np.zeros((len(positions), 3, 3))
        )
        result = self.sample_from_weight_with_hessian(positions, w)
        return ScalarSample(result.values, result.gradients)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        return self.sample_from_weight_with_hessian(
            positions, self.continental_weight.sample_with_hessian(positions)
        )

    def sample_from_weight_with_hessian(
        self, positions: np.ndarray, w: ScalarHessianSample
    ) -> ScalarHessianSample:
        result = self._sample_differentials(positions, w)
        hessian = result.hessians
        return scale_scalar_hessian_sample(
            ScalarHessianSample(
                result.values,
                result.gradients,
                (hessian + hessian.swapaxes(1, 2)) * 0.5,
            ),
            1 / 6_371_000,
        )

    def _sample_differentials(self, positions, w):
        count = len(positions)
        mul = multiply_scalar_hessian_samples
        scale = scale_scalar_hessian_sample

        def add(*samples):
            return sum_scalar_hessian_samples(samples, count)

        def shift(sample, amount):
            return ScalarHessianSample(
                sample.values + amount, sample.gradients, sample.hessians
            )

        def sub(left, right):
            return add(left, scale(right, -1))

        def noise(offset, amplitude, seed_offset, frequency, octaves=2):
            config = NoiseConfig(
                base_frequency=frequency, octaves=octaves, persistence=0.28
            )
            s = normalized_noise_with_hessian(
                positions, config, seed=self.seed + seed_offset
            )
            return ScalarHessianSample(
                offset + amplitude * (2 * s.values - 1),
                2 * amplitude * s.gradients,
                2 * amplitude * s.hessians,
            )

        def ramp(numerator, denominator):
            x = mul(numerator, positive_power_scalar_hessian_sample(denominator, -1))
            return compose_scalar_hessian_sample(
                x,
                smoothstep(x.values),
                smoothstep_derivative(x.values),
                smoothstep_second_derivative(x.values),
            )

        if not count:
            return w
        if self.profile == "thickness":
            land = noise(800, 0.16 * 6500, 401, 2.1)
            deep = add(
                noise(-3800, 0.13 * 2600, 633, 0.85, 1), noise(0, 0.13 * 400, 403, 1.25)
            )
            return add(mul(w, land), mul(shift(scale(w, -1), 1), deep))
        deep = noise(-4500, 550, 600, 0.78, 1)
        land = noise(950, 450, 601, 2.05)
        center = noise(0.56, 0.11, 602, 2.25)
        half = noise(0.16, 0.145, 603, 2.15, 1)
        depth = noise(180, 115, 604, 2.8)
        lo, hi = sub(center, half), add(center, half)
        return add(
            deep,
            mul(scale(add(depth, deep), -1), ramp(w, lo)),
            mul(depth, ramp(sub(w, lo), half)),
            scale(ramp(sub(w, center), half), 250),
            mul(shift(land, -250), ramp(sub(w, hi), shift(scale(hi, -1), 1))),
        )
