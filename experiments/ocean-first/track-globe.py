"""Run: uv run --extra viewer python experiments/ocean-first/track-globe.py"""

import argparse

import numpy as np
import pyvista as pv

from properties import coordinates, height, paint, properties
from track import branches, relief, snapshot

SEED = 42


def unwarp(lon, z, strength=1):
    # Undo coordinates() in reverse order to place the exact critical points.
    r = np.sqrt(1 - z**2)
    x, y = r * np.cos(lon), r * np.sin(lon)
    phases = np.random.default_rng(SEED).uniform(0, 2 * np.pi, 7)
    for k, phase in zip((60, 31, 16, 9, 6, 4, 3), phases[::-1], strict=True):
        a = strength * 1.25 / k * np.sin(-k * z + phase)
        c, s = np.cos(a), np.sin(a)
        x, y, z = -z, y * c + x * s, x * c - y * s
    return x, y, z


def crust_field(lon, u):
    t, rho, wave = properties(lon, u)
    thermal = (1 - u**2) * np.cos(9 * lon + 0.3)
    tracks = [branches(stage, 4096) for stage in (0, 1)]

    def sample(step):
        stage = int(step > 40)
        f = step / 40 - stage
        density = min(step, 40) * 2
        uplift = max(step - 40, 0) * 10
        elevation = height(t, rho + density * wave) + uplift * thermal
        angles, counts = snapshot(tracks[stage], stage, f)
        h = relief(angles, stage, f)
        kinds = np.r_[(h > np.roll(h, 1)).astype(int), 2, 2]
        summit = height(43, 2732)
        status = f"Density {density} kg/m3   Thermal {uplift} m   |   {len(h) // 2} minima + {len(h) // 2} passes   |   {counts[0]} regions below -2500 m"
        return (
            elevation,
            np.r_[angles, 0, 0],
            np.r_[np.zeros_like(angles), 1, -1],
            np.r_[h, summit, summit],
            kinds,
            status,
        )

    return sample


def dual_view(plot, lon, z, strength):
    from dual import Dual

    world = Dual(SEED)
    r = np.sqrt(1 - z * z)
    terrain = world.elevation(np.column_stack((r * np.cos(lon), r * np.sin(lon), z)))
    layers = []
    for ridge in (True, False):
        paths = world.paths(ridge)
        xyz = paths.reshape(-1, 3)
        positions = np.column_stack(
            unwarp(np.arctan2(xyz[:, 1], xyz[:, 0]), xyz[:, 2], strength)
        )
        height = world.elevation(xyz)
        lines = np.arange(len(xyz)).reshape(paths.shape[:2])
        for routed in (False, True):
            selected = lines[np.repeat(world.route == routed, 2)]
            graph = pv.PolyData()
            graph.points = positions
            graph.lines = np.column_stack(
                (np.full(len(selected), lines.shape[1]), selected)
            ).ravel()
            actor = plot.add_mesh(
                graph,
                color="#ffbe54" if ridge else "#52eaff",
                line_width=2.5,
                lighting=False,
                reset_camera=False,
            )
            layers.append((graph, actor, positions, height, ridge, routed))

    def sample(step):
        for graph, actor, positions, height, ridge, routed in layers:
            actor.SetVisibility(step == 0 or (step < 3 and ridge != routed))
            radius = 1.003 + (35 / 6_371_000 * height if step == 2 else 0)
            graph.points = positions * np.asarray(radius).reshape(-1, 1)
        labels = (
            "All candidate crossings",
            "Selected divides and downstream routes",
            "Networks on relief",
            "Bare relief",
        )
        status = f"{labels[step]}   |   {len(world.peaks)} highs   |   {world.route.sum()} routes   |   {(~world.route).sum()} passes"
        return terrain if step >= 2 else None, status

    return sample


def viewer(
    sphere=False,
    constructive=False,
    recursive=False,
    mixed=False,
    flexible=False,
    provinces=False,
    connected=False,
    branching=False,
    smooth=False,
    multiscale=False,
    signed=False,
    dual=False,
):
    branching = branching or smooth or multiscale
    plot = pv.Plotter(title="Crust topology", window_size=(1100, 900))
    plot.set_background("#0b1522")
    plot.enable_parallel_projection()
    globe = pv.Sphere(radius=1, theta_resolution=640, phi_resolution=321)
    xyz = globe.points.copy()
    strength = 0.52 if provinces or connected or branching or signed or dual else 1
    lon, u = coordinates(np.arctan2(xyz[:, 1], xyz[:, 0]), xyz[:, 2], SEED, strength)
    limit = 80
    if dual:
        sample = dual_view(plot, lon, u, strength)
        title = "Candidates          Routed          Relief          Bare"
        limit = 3
    elif branching:
        from branching import elevation as branch_height, field

        overlay = {}

        def geometry():
            paths = np.column_stack(unwarp(overlay["angles"], overlay["z"], strength))
            lines = np.arange(len(paths)).reshape(-1, 64)
            graph = pv.PolyData()
            graph.points = paths
            graph.lines = np.column_stack((np.full(len(lines), 64), lines)).ravel()
            return paths, graph

        if multiscale:

            def sample(step):
                nonlocal paths, graph
                result = field(lon, u, SEED, overlay, smooth=True, depth=step)(5)
                paths, graph = geometry()
                return result
        else:
            sample = field(lon, u, SEED, overlay, smooth)
            paths, graph = geometry()
        visible = not (smooth or multiscale)

        def toggle():
            nonlocal visible
            visible = not visible
            plot.actors["network"].SetVisibility(visible)
            if multiscale:
                for i in range(3):
                    plot.actors[f"markers{i}"].SetVisibility(visible)
            plot.render()

        plot.add_key_event("n", toggle)
        limit = 10
        title = "Narrow shores         N: network         Broad shoulders"
        if smooth:
            title = "Sharp seams         N: network         Rounded seams"
        if multiscale:
            limit = 2
            title = (
                "Planetary               Regional               Local      (N: network)"
            )
    elif signed:
        from signed_relief import field

        sample = field(lon, u, SEED)
        limit = 2
        title = "Planetary           Regional +/-           Local +/-     (N: points)"
        visible = False

        def toggle_points():
            nonlocal visible
            visible = not visible
            for i in range(3):
                plot.actors[f"markers{i}"].SetVisibility(visible)
            plot.render()

        plot.add_key_event("n", toggle_points)
    elif connected:
        from connected import field

        sample = field(lon, u, SEED)
        limit = 10
        title = "Submerged passes                   Land bridges"
    elif provinces:
        from provinces import SEEDS, field

        sample = field(lon, u)
        limit = len(SEEDS) - 1
        title = "Planet seed:   " + "      /      ".join(map(str, SEEDS))
    elif flexible:
        from recursive_crust import DEPTH, field

        limit = 10
        title = "Fixed                    Flank deformation                    Flexible"

        def sample(step):
            return field(lon, u, True, step / limit)(DEPTH)

    elif recursive or mixed:
        from recursive_crust import DEPTH, field

        sample = field(lon, u, mixed)
        limit = DEPTH
        title = "Mixed generations" if mixed else "Crust generations"
    elif constructive:
        from constructive import COUNT, field

        sample = field(lon, u)
        limit = COUNT
        title = "Crust insertions"
    elif sphere:
        from sphere_tracks import field

        sample = field(lon, u)
        title = (
            "Initial                         Field A                         Field B"
        )
    else:
        sample = crust_field(lon, u)
        title = "Crust                         Density                         Thermal"
    colors = ("#47f5ff", "#ffb631", "#ffffff")
    if dual:
        plot.add_text("Ridges", position=(14, 808), color="#ffbe54", font_size=13)
        plot.add_text("Valleys", position=(130, 808), color="#52eaff", font_size=13)
    else:
        for i, name in enumerate(("Minima", "Passes", "Summits")):
            plot.add_text(
                name, position=(14 + 115 * i, 808), color=colors[i], font_size=13
            )

    def update(value):
        if dual:
            elevation, status = sample(round(value))
        else:
            elevation, angles, z, h, kinds, status = sample(round(value))
        scale = 35 / 6_371_000
        if elevation is None:
            globe.points = xyz
            globe["rgb"] = np.tile(
                np.array([40, 60, 82], dtype=np.uint8), (len(xyz), 1)
            )
        else:
            globe.points = xyz * (1 + scale * elevation[:, None])
            globe["rgb"] = np.asarray(
                paint(
                    elevation,
                    [-4000, -2000, -1, 0, 700, 1800, 3500],
                    [
                        "10244c",
                        "17639c",
                        "72d5e6",
                        "f3d995",
                        "79985b",
                        "996643",
                        "fff5de",
                    ],
                )
            ).reshape(-1, 3)
        plot.add_mesh(
            globe,
            scalars="rgb",
            rgb=True,
            name="terrain",
            reset_camera=False,
            ambient=0.4,
            render=False,
        )
        if branching:
            graph.points = (
                paths
                * (
                    1.002
                    + scale
                    * branch_height(
                        overlay["raw"], 5 if smooth or multiscale else round(value)
                    )
                )[:, None]
            )
            graph["exposed"] = (h[overlay["saddles"]] > 0).astype(float)
            actor = plot.add_mesh(
                graph,
                scalars="exposed",
                clim=(0, 1),
                cmap=["#26446a", "#ffe68a"],
                show_scalar_bar=False,
                line_width=2,
                lighting=False,
                name="network",
                reset_camera=False,
                render=False,
            )
            actor.SetVisibility(visible)
        if not dual:
            points = np.column_stack(unwarp(angles, z, strength))
            points *= (1.004 + scale * h)[:, None]
        for i, color in enumerate(() if dual else colors):
            if not np.any(kinds == i):
                plot.remove_actor(f"markers{i}", reset_camera=False, render=False)
                continue
            marker = plot.add_points(
                points[kinds == i],
                color=color,
                point_size=13,
                render_points_as_spheres=True,
                lighting=False,
                name=f"markers{i}",
                reset_camera=False,
                render=False,
            )
            if multiscale or signed:
                marker.SetVisibility(visible)
        plot.add_text(
            status,
            position=(14, 854),
            font_size=11,
            color="white",
            name="status",
        )
        plot.render()

    plot.add_slider_widget(
        update,
        (0, limit),
        value=2
        if dual
        else 40
        if sphere
        else 5
        if branching and not (smooth or multiscale)
        else limit,
        pointa=(0.12, 0.07),
        pointb=(0.88, 0.07),
        title=title,
        fmt="%.0f",
        color="white",
        interaction_event="end" if smooth or multiscale else "always",
    )
    plot.camera_position = [(0, -4, 0.4), (0, 0, 0), (0, 0, 1)]
    plot.camera.parallel_scale = 1.31
    return plot


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sphere", action="store_true")
    mode.add_argument("--constructive", action="store_true")
    mode.add_argument("--recursive", action="store_true")
    mode.add_argument("--mixed", action="store_true")
    mode.add_argument("--flexible", action="store_true")
    mode.add_argument("--provinces", action="store_true")
    mode.add_argument("--connected", action="store_true")
    mode.add_argument("--branching", action="store_true")
    mode.add_argument("--smooth", action="store_true")
    mode.add_argument("--multiscale", action="store_true")
    mode.add_argument("--signed", action="store_true")
    mode.add_argument("--dual", action="store_true")
    viewer(**vars(parser.parse_args())).show()
