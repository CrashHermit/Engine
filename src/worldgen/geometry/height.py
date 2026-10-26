"""Analytic measurements of radial surfaces represented by height fields."""

import numpy as np

from src.worldgen.field.differential import ScalarSample


def radial_surface_slope(
    directions: np.ndarray,
    elevation: ScalarSample,
    *,
    radius_m: float,
) -> np.ndarray:
    """Return radial-surface slope angles in degrees from meter-height gradients."""
    tangent_gradient = (
        elevation.gradients
        - np.einsum("ni,ni->n", elevation.gradients, directions)[:, None] * directions
    )
    values = np.degrees(
        np.arctan2(
            np.linalg.norm(tangent_gradient, axis=1),
            radius_m + elevation.values,
        )
    )
    values.setflags(write=False)
    return values


def radial_surface_normals(
    directions: np.ndarray,
    elevation: ScalarSample,
    *,
    radius_m: float,
) -> np.ndarray:
    """Return outward unit normals from meter-height gradients."""
    tangent_gradient = (
        elevation.gradients
        - np.einsum("ni,ni->n", elevation.gradients, directions)[:, None] * directions
    )
    normals = (radius_m + elevation.values)[:, None] * directions - tangent_gradient
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals.setflags(write=False)
    return normals
