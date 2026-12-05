"""Surface geography for ocean influence, independent of terrain elevation."""

from dataclasses import dataclass

import numpy as np

from src.worldgen.field.differential import ScalarHessianSample, ScalarSample
from src.worldgen.field.protocols import ScalarField
from src.worldgen.utilities.curves import (
    smoothstep,
    smoothstep_derivative,
    smoothstep_second_derivative,
)


@dataclass(frozen=True, slots=True)
class CoastalMarginField:
    """Signed dimensionless margin: positive on the marine side."""

    continental_weight: ScalarField
    coastline_weight: float

    def sample(self, positions: np.ndarray) -> np.ndarray:
        values = self.coastline_weight - self.continental_weight.sample(positions)
        values.setflags(write=False)
        return values

    def sample_with_gradient(self, positions: np.ndarray) -> ScalarSample:
        sample = self.continental_weight.sample_with_gradient(positions)
        return ScalarSample(self.coastline_weight - sample.values, -sample.gradients)

    def sample_with_hessian(self, positions: np.ndarray) -> ScalarHessianSample:
        sample = self.continental_weight.sample_with_hessian(positions)
        return ScalarHessianSample(
            self.coastline_weight - sample.values, -sample.gradients, -sample.hessians
        )


@dataclass(frozen=True, slots=True)
class OceanInfluenceResponse:
    """Rise smoothly from zero at the shore to one on the marine side."""

    transition_width: float

    def sample(self, values: np.ndarray) -> np.ndarray:
        return smoothstep(values / self.transition_width)

    def derivative(self, values: np.ndarray) -> np.ndarray:
        width = self.transition_width
        return smoothstep_derivative(values / width) / width

    def second_derivative(self, values: np.ndarray) -> np.ndarray:
        width = self.transition_width
        return smoothstep_second_derivative(values / width) / width**2
