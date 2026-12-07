import numpy as np

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.geometry.icosphere import generate_icosphere


def test_default_crust_and_regional_derivatives_match_source_samples():
    geology = generate_world_field(WorldgenConfig(seed=2026)).geology
    points = generate_icosphere(8)[0][::23]
    base, regional = geology._processes.coastal, geology._processes.regional

    for sample, differentiate, step, tolerance in (
        (base.sample, base.sample_with_hessian, 0.001, 0.01),
        (regional.sample_source, regional.sample_source_hessian, 0.0005, 0.10),
    ):
        result = differentiate(points)
        np.testing.assert_allclose(result.values, sample(points), atol=1e-10)
        assert np.isfinite(result.hessians).all()
        # The upstream noise backend rounds octave coordinates to float32.
        # Test above the quantization scale, not at a machine-epsilon step.
        delta = np.array([step, 0.0, 0.0])
        before, after = differentiate(points - delta), differentiate(points + delta)
        for expected, numerical in (
            (result.gradients[:, 0], (after.values - before.values) / (2 * step)),
            (
                result.hessians[:, :, 0],
                (after.gradients - before.gradients) / (2 * step),
            ),
        ):
            assert np.linalg.norm(expected) > 0
            assert np.linalg.norm(expected - numerical) < tolerance * np.linalg.norm(
                expected
            )
