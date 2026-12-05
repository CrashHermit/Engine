"""Sea-level reference geometry, independent of actual water presence."""

from dataclasses import dataclass

from src.worldgen.field.volume import SphericalVolumeConfig, SphericalVolumeField


@dataclass(frozen=True, slots=True)
class SeaLevelConfig:
    """Reference height and full transition width as percentages of planet radius.

    The normalized planet radius is one. The reference remains meaningful even
    where water is later excluded; its 0.5 isosurface marks the reference level.
    """

    height_percent: float = 0.0
    transition_width_percent: float = 2.0


def generate_sea_level_field(config: SeaLevelConfig) -> SphericalVolumeField:
    """Construct the unwarped filled reference volume in world coordinates."""
    return SphericalVolumeField(
        SphericalVolumeConfig(
            radius=1.0 + config.height_percent / 100.0,
            transition_width=config.transition_width_percent / 100.0,
        )
    )
