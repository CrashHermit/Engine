"""Exercise numerical generation in a process where graphics imports are unavailable."""

import subprocess
import sys
from textwrap import dedent


def test_generation_and_elevation_derivatives_without_graphics():
    subprocess.run(
        [
            sys.executable,
            "-c",
            dedent(
                """
                import importlib.abc
                import sys

                blocked = {
                    "pyvista", "pyvistaqt", "PySide6", "matplotlib",
                    "vtk", "vtkmodules", "imageio",
                }

                class NoGraphics(importlib.abc.MetaPathFinder):
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname.split(".")[0] in blocked:
                            raise ModuleNotFoundError(fullname)

                sys.meta_path.insert(0, NoGraphics())

                import numpy as np
                from src.worldgen.config import WorldgenConfig
                from src.worldgen.generate import generate_world, generate_world_field

                config = WorldgenConfig(seed=2026, subdivision_frequency=2)
                world = generate_world(config)
                field = generate_world_field(config)
                points = np.array([
                    [0.0, 0.0, 0.0], [0.2, -0.3, 0.4], [1.2, -0.4, 0.6],
                ])
                components = world.field.sample_world(points).geology
                expected = (
                    ((components.coastal_elevation + components.tectonic_relief)
                     + components.volcanic_relief)
                    + components.impact_relief + components.terrain_variation
                )
                gradient = field.geology.elevation.sample_with_gradient(points)
                hessian = field.geology.elevation.sample_with_hessian(points)
                np.testing.assert_allclose(
                    gradient.values, expected, rtol=1e-11, atol=1e-12,
                )
                np.testing.assert_allclose(
                    hessian.values, expected, rtol=1e-11, atol=1e-12,
                )
                np.testing.assert_allclose(
                    hessian.gradients, gradient.gradients, rtol=1e-11, atol=1e-12,
                )
                small = field.sample_elevation_meters_with_hessian(
                    points, radius_m=3_000_000.0,
                )
                large = field.sample_elevation_meters_with_hessian(
                    points, radius_m=6_000_000.0,
                )
                for name in ("values", "gradients", "hessians"):
                    np.testing.assert_allclose(
                        getattr(small, name), getattr(hessian, name) * 3_000_000.0,
                        rtol=1e-11, atol=1e-12,
                    )
                    np.testing.assert_allclose(
                        getattr(large, name), getattr(small, name) * 2.0,
                        rtol=1e-11, atol=1e-12,
                    )
                assert not blocked.intersection(
                    name.split(".")[0] for name in sys.modules
                )
                """
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
