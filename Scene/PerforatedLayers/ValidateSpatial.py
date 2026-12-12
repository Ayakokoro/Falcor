"""Bake and render four subpixel plate configurations with matched GPIS camera samples.

Use Falcor's Python environment and a Release MeshSDFBake. All cases are rendered
at 12x12. The object is re-baked after rotation, so world-grid alignment changes.
The oblique view reuses the rotated bake. A fourth fixture tilts the rear plate
independently by 15 degrees. Lighting stays fixed in world space.
The old and XYZ cases isolate the material change. Directional cases reuse
XYZ materials. directional4_off checks the scalar fallback of the same VDB.
"""

import argparse
import base64
import json
from pathlib import Path
import shutil
import subprocess
import time

import falcor as f
import numpy as np

from SubpixelReference import _mesh, camera_directions
from ValidateMaterial import FRONT, MESH, REAR, ROOT, SCENE, write_image
from ValidateSubpixel import CAMERA_Z, FINE_ELL, FINE_M, FINE_N, FOCAL, FRAME_HEIGHT, SIZE, Z_FRONT, Z_REAR
from ValidateSubpixel import capture, ratio_and_influence


SEED = 45157
ROI = np.s_[2:10, 2:10]
# Misses stay in the survival curve all the way to the fixed far bound.
FAR = CAMERA_Z + 3.


def rotation(rx, ry):
    ax, ay = np.radians([rx, ry])
    sx, sy = np.sin([ax, ay])
    cx, cy = np.cos([ax, ay])
    return np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


def plate_vertices(rear_pose):
    vertices = _mesh()[0].copy()
    rear = vertices[:, 2] < 0.
    center = np.array([0., 0., np.mean(Z_REAR)])
    vertices[rear] = (vertices[rear] - center) @ rear_pose.T + center
    # The two plates remain disjoint and either side of object-local z=0.
    assert np.max(vertices[rear, 2]) < 0.
    return vertices


def write_mesh(folder, vertices):
    """Transform positions without changing the triangles, UVs or materials."""
    folder.mkdir(exist_ok=True)
    for name in ("PerforatedLayers.mtl", "Albedo.png"):
        shutil.copyfile(SCENE / name, folder / name)
    obj = folder / MESH.name
    lines = MESH.read_text().splitlines()
    positions = iter(vertices)
    for i, line in enumerate(lines):
        if line.startswith("v "):
            lines[i] = "v " + " ".join(f"{v:.12g}" for v in next(positions))
    obj.write_text("\n".join(lines) + "\n")
    return obj


def bake(baker, mesh, path, nodes, axis, directional):
    options = [str(baker), str(mesh), str(path), "--resolution", str(FINE_N), "--fit-lod",
               "--coarse-resolution", str(nodes), "--fine-amplitude", "0", "--fine-correlation-length", str(FINE_ELL),
               "--material", "--material-resolution", str(FINE_M), "--coarse-material-resolution", str(nodes - 1),
               "--material-layer-axis", axis, "--samples-per-cell", "256"]
    if directional:
        options.append("--spatial-fit")
    start = time.perf_counter()
    subprocess.run(options, check=True)
    return {"path": path.name, "coarse_nodes": nodes, "coarse_material_cells": nodes - 1, "axis": axis,
            "directional_kernel": directional, "bake_seconds": time.perf_counter() - start,
            "vdb_bytes_both_lods": path.stat().st_size}


def triangle_reference(vertices, origin, directions):
    """Independent first hits on the original triangles in object coordinates."""
    faces = _mesh()[1]
    rays = directions.reshape(-1, 3)
    distance = np.full(len(rays), np.inf)
    for a, b, c in vertices[faces]:
        # Moller-Trumbore with one camera origin shared by all rays.
        edge1, edge2 = b - a, c - a
        delta = origin - a
        cross = np.cross(delta, edge1)
        det = rays @ np.cross(edge2, edge1)
        inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1.e-12)
        u = (rays @ np.cross(edge2, delta)) * inv
        v = (rays @ cross) * inv
        t = (edge2 @ cross) * inv
        inside = (t > 0.) & (u >= 0.) & (v >= 0.) & (u + v <= 1.)
        np.minimum(distance, t, where=inside, out=distance)
    depth = np.where(np.isfinite(distance), distance, -1.).reshape(directions.shape[:-1])
    z = origin[2] + depth * directions[..., 2]
    rgb = np.where(depth < 0., 0., np.where(z > 0., FRONT, REAR))
    return np.stack((rgb, rgb, rgb, depth), axis=-1)


def render(app, graph, gp, settings, samples):
    # Warm up shader specializations and data uploads before timing frame + readback.
    capture(app, graph, gp, settings, 2, SEED - 2)
    start = time.perf_counter()
    values = capture(app, graph, gp, {}, samples, SEED)
    return values, (time.perf_counter() - start) * 1000. / samples


def measure(image, lit, origin, directions, rear_normal, tolerance):
    depth = image[..., 3]
    hit = depth >= 0.
    if np.any((image[..., :3] < 0.) | (image[..., :3] > 1.)) or np.any(depth[~hit] != -1.):
        raise ValueError("Invalid first-hit output")
    if np.any(hit & (depth > FAR)):
        raise ValueError("Increase the integration bound for the first-hit CDF")
    points = origin + directions * depth[..., None]
    z = points[..., 2]
    # Measure each slab along its own normal, also when they are not parallel.
    rear_z = (points - [0., 0., np.mean(Z_REAR)]) @ rear_normal + np.mean(Z_REAR)
    front = hit & (z >= Z_FRONT[0] - tolerance) & (z <= Z_FRONT[1] + tolerance)
    rear = hit & ~front & (rear_z >= Z_REAR[0] - tolerance) & (rear_z <= Z_REAR[1] + tolerance)
    outside = hit & ~(front | rear)
    # At an oblique angle the rear plate can be seen around the silhouette.
    # Restrict this second metric to rays crossing the front face's outer square.
    at_face = (Z_FRONT[1] - origin[2]) / directions[..., 2]
    xy = origin[:2] + directions[..., :2] * at_face[..., None]
    projected_rear = rear & (np.abs(xy) <= 1.).all(axis=-1)
    rgb = image[..., :3] * hit[..., None]
    maps = {"albedo": rgb.mean(axis=0, dtype=np.float64), "coverage": hit.mean(axis=0),
            "rear": rear.mean(axis=0), "outside": outside.mean(axis=0),
            "rear_under_front": projected_rear.mean(axis=0)}
    if lit is not None:
        maps["lit"] = lit[..., :3].mean(axis=0, dtype=np.float64)
    rear_ratio, influence = ratio_and_influence(rear.sum(axis=(1, 2)), hit.sum(axis=(1, 2)))
    stats = {
        "hit_area_px": float(maps["coverage"].sum()), "rear_area_px": float(maps["rear"].sum()),
        "rear_under_front_area_px": float(maps["rear_under_front"].sum()),
        "outside_depth_area_px": float(maps["outside"].sum()), "rear_depth_among_hits": rear_ratio,
        "rear_depth_ratio_se": None if influence is None else float(influence.std(ddof=1) / np.sqrt(len(influence))),
        "outside_depth_among_hits": float(outside.sum() / hit.sum()) if hit.any() else None,
        "front_depth_albedo": float(rgb[front].mean()) if front.any() else None,
        "rear_depth_albedo": float(rgb[rear].mean()) if rear.any() else None,
        "mean_albedo_among_hits": float(rgb[hit].mean()) if hit.any() else None,
    }
    # Integral of absolute CDF differences equals the L1 distance of the quantile functions.
    quantiles = np.sort(np.where(hit, depth, FAR), axis=0)
    return maps, stats, quantiles


def compare(candidate, reference):
    maps, _, depths = candidate
    ref_maps, _, ref_depths = reference
    errors = {key + "_rmse": float(np.sqrt(np.mean((value[ROI] - ref_maps[key][ROI]) ** 2)))
              for key, value in maps.items() if key in ref_maps}
    errors["first_hit_cdf_l1_world"] = float(np.abs(depths - ref_depths).mean(axis=0)[ROI].mean())
    return errors


def paired_changes(candidate, baseline, fine):
    """Estimate the RMSE change and its paired standard error under common camera/field seeds."""
    def error_and_influence(image):
        residual = (image[..., :3] - fine[..., :3])[(slice(None), *ROI)]
        mean = residual.mean(axis=0, dtype=np.float64)
        error = np.sqrt(np.mean(mean ** 2))
        influence = (residual * mean).mean(axis=(1, 2, 3)) / error if error else np.zeros(len(image))
        return error, influence

    estimate, influence = error_and_influence(candidate)
    prior, prior_influence = error_and_influence(baseline)
    depth, base = candidate[..., 3], baseline[..., 3]
    common = (depth >= 0.) & (base >= 0.)
    return {"albedo_rmse_change": float(estimate - prior),
            "albedo_rmse_change_se": float((influence - prior_influence).std(ddof=1) / np.sqrt(len(depth))),
            "changed_hit_miss_per_frame": float(np.count_nonzero((depth >= 0.) != (base >= 0.)) / len(depth)),
            "depth_mae_common_hits": float(np.abs(depth - base)[common].mean()) if common.any() else None}


def aggregate(views):
    """Pool per-pixel errors across equal-sized views and depth classes across hits."""
    summary = {}
    for name in next(iter(views.values()))["cases"]:
        if name == "mesh":
            continue
        rows = [view["cases"][name] for view in views.values()]
        area = sum(row["hit_area_px"] for row in rows)
        pooled = {}
        for key in rows[0]["vs_fine"]:
            values = np.array([row["vs_fine"][key] for row in rows])
            pooled[key] = float(np.sqrt(np.mean(values**2)) if key.endswith("_rmse") else values.mean())
        summary[name] = {"vs_fine": pooled,
                         "outside_depth_among_hits": sum(row["outside_depth_area_px"] for row in rows) / area if area else None,
                         "albedo_ms": float(np.mean([row["albedo_ms"] for row in rows])),
                         "lit_ms": float(np.mean([row["lit_ms"] for row in rows]))}
    return summary


def display(out, arrays, views, cases, samples):
    layout = {"albedo": "Albedo", "rear": "Rear depth", "outside": "Outside slabs", "lit": "Radiance"}
    width, height = 174 + len(cases) * 118, 92 + len(views) * 448
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="#fafaf8"/>',
           '<g fill="#20353a" font-family="Arial, sans-serif" font-size="13">',
           '<text x="14" y="26" font-size="19">Perforated plates at subpixel scale</text>',
           f'<text x="14" y="50">Native 12 × 12, central 8 × 8 enlarged, {samples} paired samples/pixel. '
           'All radiance panels use L / (1 + L).</text>']
    for i, title in enumerate(cases.values()):
        svg.append(f'<text x="{156 + 118*i}" y="79" font-weight="bold">{title}</text>')
    for i, view in enumerate(views):
        top = 110 + i * 448
        svg.append(f'<text x="14" y="{top-5}" font-weight="bold">{view}</text>')
        for j, (key, label) in enumerate(layout.items()):
            y = top + 104 * j
            svg.append(f'<text x="14" y="{y + 52}">{label}</text>')
            for k, case in enumerate(cases):
                field = arrays.get(f"{view}_{case}_{key}")
                if field is None:
                    continue
                if field.ndim == 2:
                    field = np.repeat(field[..., None], 3, axis=2)
                if key == "lit":
                    field = field / (1. + field)
                enlarged = np.repeat(np.repeat(field[ROI], 12, axis=0), 12, axis=1)
                image = out / "panels" / f"{view}_{case}_{key}.png"
                write_image(image, enlarged, np.ones(enlarged.shape[:2], dtype=bool))
                payload = base64.b64encode(image.read_bytes()).decode("ascii")
                svg.append(f'<image x="{156+118*k}" y="{y}" width="96" height="96" href="data:image/png;base64,{payload}"/>')
    (out / "comparison.svg").write_text("".join(svg) + "</g></svg>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/perforated-spatial")
    parser.add_argument("--baker", type=Path, default=ROOT / "build/windows-vs2022/bin/Release/MeshSDFBake.exe")
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("At least two samples per pixel are required.")
    out = args.output.resolve()
    (out / "panels").mkdir(exist_ok=True, parents=True)
    rotated = rotation(-24., 32.)
    poses = {"original": (np.eye(3), np.eye(3)), "rotated": (rotated, np.eye(3)),
             "tilted": (rotated, rotation(15., 0.))}
    views = {"Front": ("original", np.eye(3)), "Rotated": ("rotated", np.eye(3)),
             "Oblique": ("rotated", rotation(0., 35.)), "Tilted": ("tilted", np.eye(3))}
    # Keep the legacy single-axis case and a common-material control for the geometry change.
    assets = {"old4": (4, "z", False), "xyz4": (4, "xyz", False), "directional4": (4, "xyz", True),
              "old2": (2, "z", False), "xyz2": (2, "xyz", False), "directional2": (2, "xyz", True)}
    cases = {"mesh": "Triangles", "fine": "Fine 168³", "old4": "4³ iso Z", "xyz4": "4³ iso XYZ",
             "directional4": "4³ aniso XYZ", "old2": "2³ iso Z", "xyz2": "2³ iso XYZ", "directional2": "2³ aniso XYZ"}
    report = {"api": args.api, "samples_per_pixel": args.samples, "seed": SEED, "native_size": SIZE,
              "camera_distance": CAMERA_Z, "focal_length_mm": FOCAL, "frame_height_mm": FRAME_HEIGHT,
              "front_hole_pixels_axial": (np.array([.4, .5]) * FOCAL * SIZE / FRAME_HEIGHT / (CAMERA_Z - Z_FRONT[1])).tolist(),
              "fine_material_cells": FINE_M, "fine_nodes": FINE_N, "fine_ell": FINE_ELL, "fine_sigma": 0.,
              "metrics": "Errors over the central 8x8. Depth classes use plate-local slab intervals plus one fine spacing. "
                         "Rear under front excludes rays outside the front face's projected outer square. "
                         "Areas use all pixels. Misses contribute to the CDF up to a distance of 103.",
              "timing": "milliseconds per frame including synchronous readback, after two warmup frames",
              "assets": {}, "views": {}}
    for key, (pose, rear_pose) in poses.items():
        mesh = MESH if key == "original" else write_mesh(out / key, plate_vertices(rear_pose) @ pose.T)
        report["assets"][key] = {name: bake(args.baker, mesh, out / f"{key}-{name}.vdb", *config)
                                 for name, config in assets.items()}

    dev = f.Device(type=getattr(f.DeviceType, args.api))
    app = f.Testbed(width=SIZE, height=SIZE, create_window=False, device=dev)
    graph = app.create_render_graph("Spatial GPIS comparison")
    gp = graph.create_pass("GPIS", "LatticeGPISPass",
                           {"sdfFile": str(out / "original-old4.vdb"), "sdfMaterialMode": "coupled"})
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "PerforatedLayers.pyscene")
    camera = app.scene.camera
    camera.aspectRatio = 1.
    camera.focalLength = FOCAL
    camera.frameHeight = FRAME_HEIGHT
    seeds = np.arange(SEED, SEED + args.samples, dtype=np.uint32)
    camera_rays = camera_directions(SIZE, SIZE, FOCAL, seeds, FRAME_HEIGHT)
    arrays = {}
    for view, (pose_name, local_camera) in views.items():
        pose, rear_pose = poses[pose_name]
        vertices = plate_vertices(rear_pose)
        world_camera = pose @ local_camera
        camera.position = f.float3(*(world_camera[:, 2] * CAMERA_Z))
        camera.target = f.float3(0., 0., 0.)
        camera.up = f.float3(*world_camera[:, 1])
        origin = local_camera[:, 2] * CAMERA_Z
        directions = camera_rays @ local_camera.T
        width = np.ptp(vertices @ pose.T, axis=0).max() * 1.04
        fine_spacing = width / (FINE_N - 1)
        geometry = (origin, directions, rear_pose[:, 2], fine_spacing)
        mesh = measure(triangle_reference(vertices, origin, directions), None, *geometry)
        output = {"object_to_world": pose.tolist(), "camera_to_object": local_camera.tolist(),
                  "asset_group": pose_name, "fine_asset": "old4", "directional4_off_asset": "directional4",
                  "rear_rotation": rear_pose.tolist(), "fine_spacing": float(fine_spacing), "cases": {}}
        for name in [*cases, "directional4_off"]:
            print(view, name, flush=True)
            timing = {}
            if name == "mesh":
                result = mesh
            else:
                asset = {"fine": "old4", "directional4_off": "directional4"}.get(name, name)
                properties = {"sdfFile": str(out / f"{pose_name}-{asset}.vdb"),
                              "sdfLOD": "fine" if name == "fine" else "filtered",
                              "sdfDirectionalKernel": name != "directional4_off",
                              "sdfPrimaryAlbedo": True, "sdfPrimaryDistance": True}
                image, timing["albedo_ms"] = render(app, graph, gp, properties, args.samples)
                lit, timing["lit_ms"] = render(app, graph, gp,
                                               {"sdfPrimaryAlbedo": False, "sdfPrimaryDistance": False}, args.samples)
                result = measure(image, lit, *geometry)
                if name in ("old4", "old2"):
                    legacy = image
                if name in ("xyz4", "xyz2"):
                    np.testing.assert_array_equal(image[..., 3], legacy[..., 3])
                    result[1]["material_only_changes"] = paired_changes(image, legacy, fine_image)
                    isotropic = image
                if name in ("directional4", "directional2"):
                    result[1]["kernel_only_changes"] = paired_changes(image, isotropic, fine_image)
                if name == "xyz4":
                    xyz_image = image
                if name == "directional4_off":
                    output["isotropic_max_abs_difference"] = float(np.max(np.abs(image - xyz_image)))
                    np.testing.assert_allclose(image, xyz_image, rtol=0., atol=1.e-5)
                if name == "fine":
                    fine, fine_image = result, image
                    if compare(fine, mesh)["albedo_rmse"] > .04:
                        raise RuntimeError(f"{view} fine field disagrees with triangle reference")
            maps, stats, _ = result
            for key, field in maps.items():
                arrays[f"{view}_{name}_{key}"] = field
            output["cases"][name] = dict(stats, **timing, vs_mesh=compare(result, mesh))
            if name != "mesh":
                output["cases"][name]["vs_fine"] = compare(result, fine)
        report["views"][view] = output
    report["pooled"] = aggregate(report["views"])
    np.savez_compressed(out / "native-pixels.npz", **arrays)
    display(out, arrays, views, cases, args.samples)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out / "metrics.json")


if __name__ == "__main__":
    main()
