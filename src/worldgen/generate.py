"""Build the mesh-independent world fields and sampled world artifact."""

import numpy as np

from src.worldgen.climate.generate import generate_climate_field
from src.worldgen.config import WorldgenConfig
from src.worldgen.field.noise_warp import build_noise_shear_warp
from src.worldgen.geometry.icosphere import generate_icosphere
from src.worldgen.geometry.mesh import Mesh
from src.worldgen.geology.generate import generate_geology_field
from src.worldgen.model import GeneratedWorld
from src.worldgen.world import WorldField
from src.worldgen.hydrology.generate import generate_hydrology_field


def generate_world_field(config: WorldgenConfig) -> WorldField:
    """Build continuous fields independently of mesh, subdivision and radius."""
    streams = np.random.SeedSequence(config.seed).spawn(9)
    warp = build_noise_shear_warp(
        config.warp_noise, config.warp, seed=config.seed + 3000
    )
    noise_rng = np.random.default_rng(streams[4])
    noise_seeds = tuple(
        int(value)
        for value in noise_rng.integers(-(2**31), 2**31, size=4, dtype=np.int64)
    )
    variation_seed = int(
        np.random.default_rng(streams[5]).integers(-(2**31), 2**31, dtype=np.int64)
    )
    impact_seed = int(
        np.random.default_rng(streams[6]).integers(0, 2**32, dtype=np.uint32)
    )
    volcanism_seed = int(
        np.random.default_rng(streams[7]).integers(-(2**31), 2**31, dtype=np.int64)
    )
    erodibility_seed = int(
        np.random.default_rng(streams[8]).integers(-(2**31), 2**31, dtype=np.int64)
    )
    geology = generate_geology_field(
        config.geology,
        warp=warp,
        plate_rng=np.random.default_rng(streams[0]),
        crust_rng=np.random.default_rng(streams[1]),
        motion_rng=np.random.default_rng(streams[2]),
        polarity_rng=np.random.default_rng(streams[3]),
        noise_seeds=noise_seeds,
        variation_seed=variation_seed,
        impact_seed=impact_seed,
        volcanism_seed=volcanism_seed,
        erodibility_seed=erodibility_seed,
    )
    climate = generate_climate_field(
        config.climate, config.planet.rotation_axis, config.planet.orbital_normal
    )
    hydrology = generate_hydrology_field(
        config.hydrology,
        continental_weight=geology.continental_weight,
        coastline_weight=config.geology.coastal.coastline_weight,
    )
    return WorldField(geology=geology, climate=climate, hydrology=hydrology)


def generate_world(config: WorldgenConfig) -> GeneratedWorld:
    """Sample the continuous world fields at the configured icosphere centers."""
    field = generate_world_field(config)
    mesh = Mesh(*generate_icosphere(config.subdivision_frequency))
    sample = field.sample_world(mesh.vertices)
    radius_m = config.planet.radius_m
    return GeneratedWorld(
        mesh=mesh,
        geology=sample.geology,
        climate=sample.climate,
        radius_m=radius_m,
        field=field,
    )
