"""From repo root: uv run --with pillow python -m experiments.ocean-first.oceans"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from src.worldgen.config import WorldgenConfig
from src.worldgen.generate import generate_world_field
from src.worldgen.geometry.icosphere import generate_icosphere
from src.worldgen.geometry.mesh import Mesh


def area_percent(mesh):
    # Distribute each spherical triangle's solid angle among its three corners.
    a, b, c = mesh.vertices[mesh.faces.T]
    numerator = np.abs((a * np.cross(b, c)).sum(axis=1))
    denominator = 1 + (a * b + b * c + c * a).sum(axis=1)
    area = 2 * np.arctan2(numerator, denominator)
    assert np.isclose(area.sum(), 4 * np.pi)
    return np.bincount(mesh.faces.ravel(), np.repeat(area, 3)) * (100 / (12 * np.pi))


def main_ocean(mesh, area, below):
    # Hypothesis: one shared sea. Other components are unresolved, not lakes.
    i, j = mesh.edges.T
    wet = below[i] & below[j]
    graph = csr_matrix((wet[wet], (i[wet], j[wet])), shape=(len(area), len(area)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, weights=area * below)
    return below & (labels == sizes.argmax())


def sample(config, points):
    geology = generate_world_field(config).geology
    oceanic = ~geology.crust.sample(points).continental
    macro, final = np.empty((2, len(points)))
    for start in range(0, len(points), 1024):
        block = slice(start, start + 1024)
        e = geology.elevation.sample_components(points[block])
        # Regional relief is the residual after removing the four local channels.
        local = (
            e.convergent_relief
            + e.divergent_relief
            + e.transform_relief
            + e.shear_relief
        )
        macro[block] = e.coastal_elevation + (e.tectonic_relief - local)
        final[block] = e.elevation
    datum = config.hydrology.sea_level.height_percent / 100
    return oceanic, macro < datum, final < datum


def render(rows, tree):
    width, height = 420, 210
    # Equal-area cylindrical projection. Lookup only for display, never for flow.
    z, lon = np.mgrid[0:height, 0:width]
    z = 1 - 2 * (z + 0.5) / height
    lon = (2 * (lon + 0.5) / width - 1) * np.pi
    r = np.sqrt(1 - z * z)
    _, nearest = tree.query(np.stack((r * np.cos(lon), r * np.sin(lon), z), axis=-1))
    colors = ["#d9c28e", "#185484", "#4bc5c1", "#ee7956", "#a67be8"]
    canvas = Image.new("RGB", (1312, 790), "#111e2b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for col, title in enumerate(
        ("Crust material", "Base + regional tectonics", "Full geological elevation")
    ):
        draw.text((16 + col * 430, 12), title, font=font)
    for row, (seed, oceanic, macro, final) in enumerate(rows):
        for col, mask in enumerate((None, macro, final)):
            if mask is None:
                code = oceanic.astype(int)
            else:
                below, sea = mask
                code = np.select(
                    [below & ~sea, sea & ~oceanic, sea, oceanic],
                    [4, 2, 1, 3],
                    default=0,
                )
            panel = Image.fromarray(code[nearest].astype("uint8"), "P")
            panel.putpalette(bytes.fromhex("".join(c[1:] for c in colors)))
            x, y = 16 + col * 430, 43 + row * 222
            canvas.paste(panel, (x, y))
            if col == 0:
                draw.rectangle((x, y, x + 83, y + 23), fill="#111e2b")
                draw.text((x + 4, y + 1), f"Seed {seed}", font=font)
    for i, label in enumerate(
        (
            "Continental crust",
            "Oceanic crust",
            "Sea over continental crust",
            "Exposed oceanic crust",
            "Isolated below datum",
        )
    ):
        x = (16, 226, 446, 753, 1030)[i]
        draw.rectangle((x, 722, x + 16, 738), fill=colors[i])
        draw.text((x + 24, 719), label, font=font)
    draw.text(
        (16, 754),
        "Middle and right: blue + teal = largest connected area below sea level. Purple does not imply water.",
        font=font,
    )
    canvas.save(Path(__file__).with_name("oceans.png"))


def main():
    coarse, fine = (Mesh(*generate_icosphere(n)) for n in (24, 48))
    weights = area_percent(coarse), area_percent(fine)
    tree = cKDTree(fine.vertices)
    distance, shared = tree.query(coarse.vertices)
    assert distance.max() < 1e-12
    rows = []
    print(
        "seed stage oceanic below main isolated sea_on_continent exposed_oceanic changed_at_shared_points"
    )
    for seed in (7, 42, 123):
        oceanic, macro, final = sample(WorldgenConfig(seed=seed), fine.vertices)
        masks = []
        for name, below in [("macro", macro), ("final", final)]:
            sea = main_ocean(fine, weights[1], below)
            coarse_sea = main_ocean(coarse, weights[0], below[shared])
            masks.append((below, sea))
            metrics = (
                oceanic,
                below,
                sea,
                below & ~sea,
                sea & ~oceanic,
                ~below & oceanic,
            )
            print(
                seed,
                name,
                *(f"{weights[1][m].sum():.3f}" for m in metrics),
                np.count_nonzero(coarse_sea != sea[shared]),
            )
        print(
            "main ocean change (% planet)",
            round(weights[1][masks[0][1] != masks[1][1]].sum(), 3),
        )
        rows.append((seed, oceanic, *masks))
    render(rows, tree)


if __name__ == "__main__":
    main()
