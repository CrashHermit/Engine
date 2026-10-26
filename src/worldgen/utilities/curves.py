"""Reusable scalar curve functions."""

from dataclasses import dataclass


import numpy as np
from numba.extending import register_jitable


@register_jitable
def clamp_unit(value: float) -> float:
    """Clamp a scalar to the closed unit interval."""
    return min(max(value, 0.0), 1.0)


@register_jitable
def smoothstep_scalar(value: float) -> float:
    """Return the clamped C2 quintic transition without array operations."""
    clipped = clamp_unit(value)
    return clipped * clipped * clipped * (clipped * (6.0 * clipped - 15.0) + 10.0)


def smoothstep(values: np.ndarray) -> np.ndarray:
    """Return the clamped C2 quintic transition."""
    clipped = np.clip(values, 0.0, 1.0)
    return clipped * clipped * clipped * (clipped * (6.0 * clipped - 15.0) + 10.0)


@register_jitable
def smoothstep_derivative_scalar(value: float) -> float:
    """Return the first derivative of the clamped quintic transition."""
    if value <= 0.0 or value >= 1.0:
        return 0.0
    complement = 1.0 - value
    return 30.0 * value * value * complement * complement


def smoothstep_derivative(values: np.ndarray) -> np.ndarray:
    """Return the first derivative of the clamped quintic transition for arrays."""
    clipped = np.clip(values, 0.0, 1.0)
    complement = 1.0 - clipped
    return 30.0 * clipped * clipped * complement * complement


@register_jitable
def smoothstep_second_derivative_scalar(value: float) -> float:
    """Return the second derivative of the clamped quintic transition."""
    if value <= 0.0 or value >= 1.0:
        return 0.0
    return 60.0 * value * (1.0 - value) * (1.0 - 2.0 * value)


def smoothstep_second_derivative(values: np.ndarray) -> np.ndarray:
    """Return the second derivative of the clamped quintic transition for arrays."""
    clipped = np.clip(values, 0.0, 1.0)
    return 60.0 * clipped * (1.0 - clipped) * (1.0 - 2.0 * clipped)


def smooth_upper_bound(
    values: np.ndarray, *, upper: float, transition_half_width: float
) -> np.ndarray:
    """Cap values with a C2 quartic knee around a positive upper bound.

    Below ``upper - transition_half_width`` the input is unchanged. Above
    ``upper + transition_half_width`` the result is exactly ``upper``.
    The caller supplies a positive half-width. Value and the first two
    derivatives match the identity and constant branches at both joins.
    """
    values = np.asarray(values, dtype=np.float64)
    lower = upper - transition_half_width
    position = np.clip((values - lower) / (2.0 * transition_half_width), 0.0, 1.0)
    complement = 1.0 - position
    rounded = upper - transition_half_width * complement**3 * (1.0 + position)
    return np.where(values <= lower, values, rounded)


def smooth_upper_bound_derivative(
    values: np.ndarray, *, upper: float, transition_half_width: float
) -> np.ndarray:
    """Return the derivative of :func:`smooth_upper_bound` by input value."""
    lower = upper - transition_half_width
    position = np.clip((values - lower) / (2.0 * transition_half_width), 0.0, 1.0)
    complement = 1.0 - position
    return complement * complement * (1.0 + 2.0 * position)


def smooth_upper_bound_second_derivative(
    values: np.ndarray, *, upper: float, transition_half_width: float
) -> np.ndarray:
    """Return the second derivative of :func:`smooth_upper_bound` by input value."""
    lower = upper - transition_half_width
    position = np.clip((values - lower) / (2.0 * transition_half_width), 0.0, 1.0)
    return -3.0 * position * (1.0 - position) / transition_half_width


@register_jitable
def saturating_response(values: np.ndarray | float, scale: float) -> np.ndarray | float:
    """Smoothly saturate signed motion amplitudes without changing their sign."""
    return values / np.hypot(values, scale)


@register_jitable
def saturating_response_derivative(
    values: np.ndarray | float, scale: float
) -> np.ndarray | float:
    """Return the derivative of :func:`saturating_response` by input value.

    The caller supplies a positive scale.
    """
    denominator = np.hypot(values, scale)
    return scale * scale / (denominator * denominator * denominator)


@register_jitable
def saturating_response_second_derivative(
    values: np.ndarray | float, scale: float
) -> np.ndarray | float:
    """Return the second derivative of :func:`saturating_response`."""
    denominator = np.hypot(values, scale)
    return -3.0 * scale * scale * values / (denominator**5)


@dataclass(frozen=True, slots=True)
class UpperBoundResponse:
    """Configured C2 upper cap usable as a scalar field response."""

    upper: float
    transition_half_width: float

    def sample(self, values: np.ndarray) -> np.ndarray:
        return smooth_upper_bound(
            values, upper=self.upper, transition_half_width=self.transition_half_width
        )

    def derivative(self, values: np.ndarray) -> np.ndarray:
        return smooth_upper_bound_derivative(
            values, upper=self.upper, transition_half_width=self.transition_half_width
        )

    def second_derivative(self, values: np.ndarray) -> np.ndarray:
        return smooth_upper_bound_second_derivative(
            values, upper=self.upper, transition_half_width=self.transition_half_width
        )
