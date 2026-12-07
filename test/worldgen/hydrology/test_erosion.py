import numpy as np
from scipy.sparse import diags

from src.worldgen.hydrology.erosion import solve_erosion


def test_steep_reaches_erode_and_deposit_on_a_shallow_reach():
    angle = np.arange(4) * 0.001
    points = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(4)))
    height = np.array([0.0, 1.0, 1000.0, 2000.0])
    graph = diags([1.0, 1.0], [-1, 1], shape=(4, 4), format="csr")
    field = solve_erosion(
        points,
        height,
        graph,
        np.ones(4),
        height == 0,
        radius_m=1_000_000,
        support_radius=0.0015,
        passes=1,
    )
    np.testing.assert_array_equal(height, [0, 1, 1000, 2000])
    assert field.changes_m[0] == 0
    assert field.changes_m[1] > 0
    assert np.all(field.changes_m[2:] < 0)
    assert field.changes_m.sum() < 0  # Some sediment reaches the ocean.
    between = points[1:3].mean(axis=0, keepdims=True)
    sampled = field.sample(between)[0]
    assert field.changes_m[2] < sampled < field.changes_m[1]
