"""Concrete analytic shear fields shared by coordinate-warp tests."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AnalyticShear:
    mode: str

    def _sample(self, positions, axis):
        x, y = positions.T
        values = np.zeros(len(positions))
        gradients = np.zeros((len(positions), 2))
        hessians = np.zeros((len(positions), 2, 2))
        thirds = np.zeros((len(positions), 2, 2, 2))
        if self.mode == "zero":
            pass
        elif self.mode == "translation":
            values[:] = (0.0, 1.0, 0.25)[axis]
        elif self.mode == "linear":
            values = x.copy()
            gradients[:, 0] = 1.0
        elif self.mode == "linear_x":
            if axis == 0:
                values = x.copy()
                gradients[:, 0] = 1.0
        elif self.mode == "quadratic_x":
            if axis == 0:
                values = x**2
                gradients[:, 0] = 2.0 * x
                hessians[:, 0, 0] = 2.0
        elif self.mode == "sinusoidal":
            values = np.sin(x) + 0.5 * np.cos(y)
            gradients[:, 0] = np.cos(x)
            gradients[:, 1] = -0.5 * np.sin(y)
            hessians[:, 0, 0] = -np.sin(x)
            hessians[:, 1, 1] = -0.5 * np.cos(y)
            thirds[:, 0, 0, 0] = -np.cos(x)
            thirds[:, 1, 1, 1] = 0.5 * np.sin(y)
        elif self.mode == "cubic_polynomial":
            values = 0.2 * x**2 + 0.3 * x * y - 0.1 * y**2 + 0.04 * x**3
            gradients[:, 0] = 0.4 * x + 0.3 * y + 0.12 * x**2
            gradients[:, 1] = 0.3 * x - 0.2 * y
            hessians[:, 0, 0] = 0.4 + 0.24 * x
            hessians[:, 0, 1] = hessians[:, 1, 0] = 0.3
            hessians[:, 1, 1] = -0.2
            thirds[:, 0, 0, 0] = 0.24
        else:
            raise ValueError(self.mode)
        return values, gradients, hessians, thirds

    def sample(self, positions, iteration, axis, frequency_multiplier):
        return self._sample(positions * frequency_multiplier, axis)[0]

    def sample_with_gradient(self, positions, iteration, axis, frequency_multiplier):
        values, gradients, _, _ = self._sample(positions * frequency_multiplier, axis)
        return values, gradients * frequency_multiplier

    def sample_with_hessian(self, positions, iteration, axis, frequency_multiplier):
        values, gradients, hessians, _ = self._sample(
            positions * frequency_multiplier, axis
        )
        return (
            values,
            gradients * frequency_multiplier,
            hessians * frequency_multiplier**2,
        )

    def sample_with_third_derivatives(
        self, positions, iteration, axis, frequency_multiplier
    ):
        values, gradients, hessians, thirds = self._sample(
            positions * frequency_multiplier, axis
        )
        return (
            values,
            gradients * frequency_multiplier,
            hessians * frequency_multiplier**2,
            thirds * frequency_multiplier**3,
        )
