"""Experimental drainage trees and continuous valley cuts on a unit sphere."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src.worldgen.utilities.curves import smoothstep


@dataclass(frozen=True, slots=True)
class DrainageGraph:
    """Unit-sphere nodes, downstream parent indices, and radius-fraction beds."""

    nodes: np.ndarray
    downstream: np.ndarray
    bed: np.ndarray


def grow_drainage_graph(
    height: Callable[[np.ndarray], np.ndarray],
    outlet: np.ndarray,
    uphill: np.ndarray,
    *,
    seed: int,
    step: float,
) -> DrainageGraph:
    """Grow one tree upstream, preferring terrain that rises toward headwaters.

    The outlet and uphill heading select the experiment basin. No surface grid
    is built; only candidate branch nodes sample the base elevation.
    """
    rng = np.random.default_rng(seed)
    nodes = [outlet]
    downstream = [-1]
    ground = [height(outlet[None, :])[0]]
    beds = [ground[0] - step * 0.006]

    def grow(parent: int, heading: np.ndarray, length: int) -> tuple[int, np.ndarray]:
        for _ in range(length):
            start = nodes[parent]
            forward = heading - np.dot(heading, start) * start
            forward /= np.linalg.norm(forward)
            across = np.cross(start, forward)
            angles = np.linspace(-0.48, 0.48, 7) + rng.uniform(-0.1, 0.1)
            directions = (
                np.cos(angles)[:, None] * forward + np.sin(angles)[:, None] * across
            )
            options = np.cos(step) * start + np.sin(step) * directions
            heights = height(options)
            floor = np.maximum(beds[parent] + step * 0.002, heights - step * 0.012)
            score = np.abs(heights - ground[parent] - step * 0.016) / step
            score += 0.012 * np.abs(angles)
            clear = (
                np.min(
                    np.linalg.norm(options[:, None] - np.asarray(nodes), axis=2), axis=1
                )
                > step * 0.55
            )
            eligible = np.flatnonzero(clear & (floor < heights))
            if len(eligible) == 0:
                break
            index = eligible[np.argmin(score[eligible])]
            nodes.append(options[index])
            ground.append(heights[index])
            beds.append(floor[index])
            downstream.append(parent)
            heading = nodes[-1] - start
            parent = len(nodes) - 1
        return parent, heading

    junction, heading = 0, uphill
    for side in (-1, 1, -1, 1):
        previous = junction
        junction, heading = grow(junction, heading, 5)
        if junction == previous:
            break
        forward = heading / np.linalg.norm(heading)
        across = np.cross(nodes[junction], forward)
        branch, branch_heading = grow(junction, forward + side * 1.15 * across, 8)
        if branch != junction:
            forward = branch_heading / np.linalg.norm(branch_heading)
            across = np.cross(nodes[branch], forward)
            grow(branch, forward - side * 0.85 * across, 5)
            grow(branch, forward + side * 0.75 * across, 6)
    return DrainageGraph(np.array(nodes), np.array(downstream), np.array(beds))


@dataclass(frozen=True, slots=True)
class DrainageValleyField:
    """Continuous radius-fraction height cut near a fixed drainage graph.

    Width is in unit-sphere chord units. Only values: the deepest applicable
    profile wins where valley supports overlap; derivatives may not agree there.
    """

    graph: DrainageGraph
    width: float

    def sample(self, positions: np.ndarray, base_height: np.ndarray) -> np.ndarray:
        nodes, downstream, bed = self.graph.nodes, self.graph.downstream, self.graph.bed
        area = np.ones(len(nodes))
        for child in range(len(nodes) - 1, 0, -1):
            area[downstream[child]] += area[child]
        cuts = np.zeros(len(positions))
        for child, parent in enumerate(downstream[1:], start=1):
            start = nodes[parent]
            chord = nodes[child] - start
            offset = positions - start
            along = np.clip(np.sum(offset * chord, axis=1) / np.dot(chord, chord), 0, 1)
            distance = np.linalg.norm(offset - along[:, None] * chord, axis=1)
            width = self.width * (area[child] / max(1, area[0] - 1)) ** 0.22
            lateral = distance / width
            floor = bed[parent] + along * (bed[child] - bed[parent])
            valley = floor + 0.1 * width * lateral**2
            cut = smoothstep(1 - lateral) * np.maximum(base_height - valley, 0)
            np.maximum(cuts, cut, out=cuts)
        cuts = -cuts
        cuts.setflags(write=False)
        return cuts
