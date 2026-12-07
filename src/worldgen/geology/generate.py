"""Construct the configured geological process graph and public field collection."""

import numpy as np

from src.worldgen.field.boundary_motion import BoundaryMotionField
from src.worldgen.field.boundary_transport import TransportedBoundaryVectorField
from src.worldgen.field.boundary_vector import BoundaryVectorField
from src.worldgen.field.compose import InverseCoordinateField, PushforwardVectorField
from src.worldgen.field.interaction import BoundaryInteractionField
from src.worldgen.field.region_influence import (
    RegionInfluenceConfig,
    RegionInfluenceField,
)
from src.worldgen.field.region_overlap import RegionOverlapField
from src.worldgen.field.seeds import generate_seed_cloud
from src.worldgen.field.voronoi import VoronoiField3D
from src.worldgen.field.warp import ShearWarpField
from src.worldgen.geology.crust_base import CrustBaseField
from src.worldgen.geology.regional_tectonics import RegionalTectonicsField
from src.worldgen.geology.config import GeologyConfig
from src.worldgen.geology.crust import build_crust_field
from src.worldgen.geology.density import CrustDensityField
from src.worldgen.geology.erodibility import ErodibilityField
from src.worldgen.geology.field import GeologyField, _GeologyProcesses
from src.worldgen.geology.impact import generate_impact_field
from src.worldgen.geology.inputs import GeologySourceRefs
from src.worldgen.geology.interaction import TectonicContextField
from src.worldgen.geology.material import CrustInfluenceField, ContinentalWeightField
from src.worldgen.geology.plates import build_plate_motion_field
from src.worldgen.geology.ridge_detail import RidgeDetailField
from src.worldgen.geology.subduction_preference import SubductionPreferenceField
from src.worldgen.geology.variation import TerrainVariationField
from src.worldgen.geology.volcanism import VolcanicField


def generate_geology_field(
    config: GeologyConfig,
    *,
    warp: ShearWarpField,
    plate_rng: np.random.Generator,
    crust_rng: np.random.Generator,
    motion_rng: np.random.Generator,
    polarity_rng: np.random.Generator,
    noise_seeds: tuple[int, int, int, int],
    variation_seed: int,
    impact_seed: int,
    volcanism_seed: int,
    erodibility_seed: int,
) -> GeologyField:
    """Build one shared process graph and its world-coordinate geology views."""
    partition = VoronoiField3D(
        generate_seed_cloud(config.plates.plate_count, rng=plate_rng)
    )
    plate_influence = RegionInfluenceField(
        partition,
        RegionInfluenceConfig(config.plates.transition_half_width_percent / 100.0),
    )
    crust = build_crust_field(config.crust, rng=crust_rng)
    crust_influence = RegionInfluenceField(
        crust.partition,
        RegionInfluenceConfig(config.crust.transition_half_width_percent / 100.0),
    )
    material = CrustInfluenceField(crust, crust_influence)
    preference = SubductionPreferenceField(crust, crust_influence)
    rotations = build_plate_motion_field(
        partition, config.plates.motion, rng=motion_rng
    )
    overlap = RegionOverlapField(plate_influence)
    inverse_warp = InverseCoordinateField(warp)
    raw_vectors = BoundaryVectorField(overlap, rotations)
    vectors = TransportedBoundaryVectorField(raw_vectors, inverse_warp)
    motion = BoundaryMotionField(vectors, config=config.boundary_motion)
    pair_signs = np.zeros(
        (len(partition.seeds), len(partition.seeds)), dtype=np.float64
    )
    pair_rows = plate_influence.region_pairs
    signs = np.where(polarity_rng.integers(0, 2, size=len(pair_rows)) == 0, -1.0, 1.0)
    pair_signs[pair_rows[:, 0], pair_rows[:, 1]] = signs
    pair_signs[pair_rows[:, 1], pair_rows[:, 0]] = -signs
    pair_signs.setflags(write=False)
    context = TectonicContextField(
        ContinentalWeightField(material),
        PushforwardVectorField(inverse_warp, preference),
        pair_signs,
        directed=True,
        blend=config.material_blend,
        polarity=config.polarity,
    )
    sources = GeologySourceRefs(
        warp, plate_influence, overlap, motion, material, preference, context
    )
    interaction = BoundaryInteractionField(motion)
    density = CrustDensityField(config.density, noise_seeds[3])
    erodibility = ErodibilityField(config.erodibility, erodibility_seed)
    coastal = CrustBaseField(ContinentalWeightField(material), noise_seeds[0])
    regional = RegionalTectonicsField(
        sources, noise_seeds[1], config.motion_response_scale
    )
    ridge_detail = RidgeDetailField(noise_seeds[0] ^ 0x13579B, config.ridge_detail)
    volcanism = VolcanicField(sources, volcanism_seed, warp, config.volcanism)
    impact = generate_impact_field(config.impacts, seed=impact_seed)
    variation = TerrainVariationField(config.variation, variation_seed)
    return GeologyField(
        _GeologyProcesses(
            sources=sources,
            interaction=interaction,
            coastal=coastal,
            regional=regional,
            ridge_detail=ridge_detail,
            volcanism=volcanism,
            impact=impact,
            variation=variation,
            density=density,
            erodibility=erodibility,
            rotations=rotations,
            config=config,
        )
    )
