import numpy as np

from src.worldgen.geology.drainage import DrainageValleyField, grow_drainage_graph


def test_generated_network_branches_and_beds_descend_to_one_outlet():
    graph = grow_drainage_graph(
        lambda p: 0.025 * p[:, 0],
        np.array([0.0, 0, 1]),
        np.array([1.0, 0, 0]),
        seed=73,
        step=0.002,
    )
    parents = graph.downstream[1:]
    assert np.count_nonzero(np.bincount(parents) > 1) >= 2
    assert np.all(parents < np.arange(1, len(graph.nodes)))
    assert np.all(graph.bed[parents] < graph.bed[1:])
    np.testing.assert_allclose(np.linalg.norm(graph.nodes, axis=1), 1)

    points = np.vstack((graph.nodes, [0, 0, -1]))
    base = 0.025 * points[:, 0]
    narrow = DrainageValleyField(graph, 0.001).sample(points, base)
    broad = DrainageValleyField(graph, 0.004)
    cuts = broad.sample(points, base)
    assert np.all(cuts <= narrow)
    assert cuts[0] < 0
    assert cuts[-1] == 0
    np.testing.assert_array_equal(
        cuts,
        np.concatenate(
            (broad.sample(points[:5], base[:5]), broad.sample(points[5:], base[5:]))
        ),
    )
