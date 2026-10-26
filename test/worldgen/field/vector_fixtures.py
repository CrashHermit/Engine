import numpy as np

from src.worldgen.field.differential import VectorHessianSample, VectorSample


class ConstantRegionVectors:
    def __init__(self, values: np.ndarray) -> None:
        self.values = np.asarray(values, dtype=np.float64)

    def sample_regions(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> np.ndarray:
        return self.values[region_ids]

    def sample_regions_with_jacobian(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> VectorSample:
        values = self.sample_regions(positions, region_ids)
        return VectorSample(values, np.zeros((len(values), 3, 3), dtype=np.float64))

    def sample_regions_with_hessian(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> VectorHessianSample:
        sample = self.sample_regions_with_jacobian(positions, region_ids)
        return VectorHessianSample(
            sample.values, sample.jacobians, np.zeros((len(sample.values), 3, 3, 3))
        )


class AffineRegionVectors:
    def __init__(self, matrix: np.ndarray, offsets: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.offsets = np.asarray(offsets, dtype=np.float64)

    def sample_regions(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> np.ndarray:
        return positions @ self.matrix.T + self.offsets[region_ids]

    def sample_regions_with_jacobian(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> VectorSample:
        values = self.sample_regions(positions, region_ids)
        jacobians = np.broadcast_to(self.matrix, (len(values), 3, 3))
        return VectorSample(values, jacobians)

    def sample_regions_with_hessian(
        self, positions: np.ndarray, region_ids: np.ndarray
    ) -> VectorHessianSample:
        sample = self.sample_regions_with_jacobian(positions, region_ids)
        return VectorHessianSample(
            sample.values, sample.jacobians, np.zeros((len(sample.values), 3, 3, 3))
        )
