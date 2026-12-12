"""Compare fine and directly fitted coarse GPIS assets at identical native 12 x 12 resolution.

Run with Falcor's Python bindings, NumPy, and a Release MeshSDFBake. Distances and
RGB statistics use linear outputs before any display transform. The comparison SVG
enlarges the center-phase native images with nearest-neighbor replication.
"""

import argparse
import base64
import json
from pathlib import Path
import subprocess

import falcor as f
import numpy as np

from SubpixelReference import ray_z, reference
from ValidateMaterial import FRONT, MESH, REAR, ROOT, SCENE, write_image


SIZE = 12
CAMERA_Z = 100.
FOCAL = 320.
FRAME_HEIGHT = 24.
PIXEL_WIDTH = CAMERA_Z * FRAME_HEIGHT / (FOCAL * SIZE)
PHASES = [(0., 0.), (.25, -.25)]  # translations in screen pixels at z=0
Z_FRONT = (.127777777778, .35)
Z_REAR = (-.572222222222, -.35)
SPLIT = .5 * (Z_FRONT[0] + Z_REAR[1])
FINE_N = 168
FINE_M = 16
FINE_H = 2.08 / (FINE_N - 1)
FINE_ELL = .045


def bake(baker, out, k, m):
    asset = out / f"fine{FINE_N}-coarse{k}-material{m}.vdb"
    subprocess.run([str(baker), str(MESH), str(asset), "--resolution", str(FINE_N),
                    "--fit-lod", "--coarse-resolution", str(k), "--fine-amplitude", "0",
                    "--fine-correlation-length", str(FINE_ELL), "--material", "--material-resolution", str(FINE_M),
                    "--coarse-material-resolution", str(m), "--material-layer-axis", "z", "--samples-per-cell", "256"],
                   check=True)
    return asset


def capture(app, graph, gp, setting, samples, seed):
    gp.set_properties(dict(setting, seed=seed))
    data = np.empty((samples, SIZE, SIZE, 4), dtype=np.float32)
    # LatticeGPISPass advances its frameSeed by one per frame after a property reset.
    for i in range(samples):
        app.frame()
        data[i] = graph.get_output("GPIS.color").to_numpy()
    if not np.isfinite(data).all():
        raise RuntimeError(f"Non-finite render: {setting}")
    return data


def ratio_and_influence(numerator, denominator):
    """Ratio over all samples, and per-seed influences for a paired standard error."""
    if not denominator.sum():
        return None, None
    q = numerator.sum() / denominator.sum()
    return float(q), (numerator - q * denominator) / denominator.mean()


def measure(image, lit, direction_z, truth, roi):
    depth = image[..., 3]
    hit = depth >= 0
    if (depth[~hit] != -1.).any() or np.any((image[..., :3] < 0.) | (image[..., :3] > 1.)):
        raise RuntimeError("Invalid albedo or miss distance")
    z = CAMERA_Z + depth * direction_z
    # Side of the mid-gap plane is meaningful even when a reconstruction creates
    # surfaces in empty space. Also count those off-slab hits explicitly.
    rear = hit & (z < SPLIT)
    front = hit & ~rear
    dz = FINE_H  # tolerance on each physical slab, reported in world units
    near_front = (z >= Z_FRONT[0] - dz) & (z <= Z_FRONT[1] + dz)
    near_rear = (z >= Z_REAR[0] - dz) & (z <= Z_REAR[1] + dz)

    def albedo_at_depth(mask):
        colors = image[..., :3][hit & mask]
        return float(colors.mean(dtype=np.float64)) if colors.size else None

    hit_per_seed = hit.sum(axis=(1, 2))
    rear_per_seed = rear.sum(axis=(1, 2))
    rear_fraction, influence = ratio_and_influence(rear_per_seed, hit_per_seed)
    physical_rear_fraction, physical_influence = ratio_and_influence((hit & near_rear).sum(axis=(1, 2)), hit_per_seed)
    albedo_samples = np.where(hit[..., None], image[..., :3], 0.)
    maps = {
        "coverage": hit.mean(axis=0), "rear": rear.mean(axis=0),
        "physical_rear": (hit & near_rear).mean(axis=0),
        "albedo": albedo_samples.mean(axis=0, dtype=np.float64), "lit": lit[..., :3].mean(axis=0, dtype=np.float64),
    }
    # Fixed 8 x 8 ROI includes every possible hit on the padded 2.08-unit cube
    # for these camera phases, plus the entire two-pixel support of the tent.
    assert not hit[:, ~roi].any()
    truth_cov = truth["front"] + truth["rear"]
    stats = {
        "hit_area_px": float(maps["coverage"].sum()),
        "rear_area_px": float(maps["rear"].sum()),
        "rear_side_among_hits": rear_fraction,
        "rear_side_ratio_se": None if influence is None else float(influence.std(ddof=1)/np.sqrt(len(influence))),
        "mean_albedo_on_hits": float(albedo_samples.sum(dtype=np.float64)/(3*hit.sum())) if hit.any() else None,
        "front_side_albedo": float(image[..., :3][front].mean(dtype=np.float64)) if front.any() else None,
        "rear_side_albedo": float(image[..., :3][rear].mean(dtype=np.float64)) if rear.any() else None,
        "median_front_side_depth": float(np.median(depth[front])) if front.any() else None,
        "median_rear_side_depth": float(np.median(depth[rear])) if rear.any() else None,
        "physical_front_slab_among_hits": float((hit & near_front).sum()/hit.sum()) if hit.any() else None,
        "physical_rear_slab_among_hits": physical_rear_fraction,
        "albedo_in_front_depth_range": albedo_at_depth(near_front),
        "albedo_in_rear_depth_range": albedo_at_depth(near_rear),
        "physical_rear_slab_ratio_se": None if physical_influence is None else float(physical_influence.std(ddof=1)/np.sqrt(len(physical_influence))),
        "gap_or_outside_slabs_among_hits": float((hit & ~(near_front | near_rear)).sum()/hit.sum()) if hit.any() else None,
        "roi_coverage_mae_vs_mesh": float(np.abs(maps["coverage"] - truth_cov)[roi].mean()),
        "roi_rear_probability_mae_vs_mesh": float(np.abs(maps["rear"] - truth["rear"])[roi].mean()),
        "roi_physical_rear_probability_mae_vs_mesh": float(np.abs(maps["physical_rear"] - truth["rear"])[roi].mean()),
        "roi_albedo_rmse_vs_mesh": float(np.sqrt(np.mean((maps["albedo"][roi] - truth["albedo"][roi, None])**2))),
    }
    seeds = {
        "albedo": albedo_samples[:, roi].mean(axis=(1,2), dtype=np.float64),
        "lit": lit[..., :3][:, roi].mean(axis=(1,2), dtype=np.float64),
        "rear": influence,
        "physical_rear": physical_influence,
    }
    return maps, stats, seeds


def compare(maps, stats, seeds, fine_maps, fine_stats, fine_seeds, roi):
    result = {}
    for name in ("coverage", "rear", "physical_rear", "albedo", "lit"):
        diff = (maps[name] - fine_maps[name])[roi]
        result["roi_" + name + "_rmse"] = float(np.sqrt(np.mean(diff**2)))
    for name in ("albedo", "lit"):
        paired = seeds[name] - fine_seeds[name]
        result["roi_" + name + "_signed_difference"] = float(paired.mean())
        result["roi_" + name + "_paired_se"] = float(paired.std(ddof=1)/np.sqrt(len(paired)))
    if seeds["rear"] is not None and fine_seeds["rear"] is not None:
        influence = seeds["rear"] - fine_seeds["rear"]
        result["rear_fraction_difference"] = stats["rear_side_among_hits"] - fine_stats["rear_side_among_hits"]
        result["rear_fraction_paired_se"] = float(influence.std(ddof=1)/np.sqrt(len(influence)))
        physical = seeds["physical_rear"] - fine_seeds["physical_rear"]
        result["physical_rear_fraction_difference"] = stats["physical_rear_slab_among_hits"] - fine_stats["physical_rear_slab_among_hits"]
        result["physical_rear_fraction_paired_se"] = float(physical.std(ddof=1)/np.sqrt(len(physical)))
    return result


def display(out, rows, samples):
    names = {"fine": "Fine 168³", "coarse_mean": "4³ mean only", "coarse_filtered": "4³ fitted GP",
             "coarse_mat16": "4³ GP / 16³ material", "single_mean": "2³ mean only", "single_filtered": "2³ fitted GP"}
    layout = [("albedo", "Primary albedo on black"), ("physical_rear", "First-hit probability in rear slab"),
              ("lit", "Path-traced radiance")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="602" viewBox="0 0 1056 602">',
           '<rect width="100%" height="100%" fill="#f7f7f4"/><g fill="#181817" font-family="Arial,sans-serif">',
           '<text x="15" y="26" font-size="19">Subpixel holes at native 12 × 12</text>',
           f'<text x="15" y="47" font-size="12">Center phase · paired {samples} samples/pixel · nearest-neighbor enlargement · '
           'all radiance panels use the same L/(1+L) display curve</text>']
    for i, (key, title) in enumerate(names.items()):
        svg.append(f'<text x="{15+174*i}" y="72" font-size="14">{title}</text>')
        for j, (name, label) in enumerate(layout):
            image = rows[key][name]
            if name == "lit":
                image = image / (1.+image)
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=2)
            path = out / f"{key}-{name}.png"
            write_image(path, image, np.ones((SIZE, SIZE), dtype=bool))
            # Embed pre-enlarged samples for consistent output in SVG rasterizers.
            zoom = np.repeat(np.repeat(image, 12, axis=0), 12, axis=1)
            tmp = out / f".panel-{key}-{name}.png"
            write_image(tmp, zoom, np.ones(zoom.shape[:2], dtype=bool))
            data = base64.b64encode(tmp.read_bytes()).decode("ascii")
            tmp.unlink()
            x, y = 15 + i*174, 101 + j*169
            svg.append(f'<image x="{x}" y="{y}" width="144" height="144" href="data:image/png;base64,{data}"/>')
            if i == 0:
                svg.append(f'<text x="15" y="{y-7}" font-size="11">{label}</text>')
    (out/"comparison.svg").write_text("".join(svg)+"</g></svg>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"build/perforated-subpixel")
    parser.add_argument("--baker", type=Path, default=ROOT/"build/windows-vs2022/bin/Release/MeshSDFBake.exe")
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least two")
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    main_asset = bake(args.baker, out, 4, 3)
    control = bake(args.baker, out, 4, FINE_M)
    single = bake(args.baker, out, 2, 1)
    cases = [("fine", main_asset, "fine", FINE_N, FINE_M), ("coarse_mean", main_asset, "meanOnly", 4, 3),
             ("coarse_filtered", main_asset, "filtered", 4, 3), ("coarse_mat16", control, "filtered", 4, FINE_M),
             ("single_mean", single, "meanOnly", 2, 1), ("single_filtered", single, "filtered", 2, 1)]
    dev = f.Device(type=getattr(f.DeviceType, args.api))
    app = f.Testbed(width=SIZE, height=SIZE, create_window=False, device=dev)
    graph = app.create_render_graph("Native subpixel comparison")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {"sdfFile": str(main_asset), "sdfMaterialMode": "coupled"})
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE/"PerforatedLayers.pyscene")
    camera = app.scene.camera
    camera.aspectRatio = 1.
    camera.focalLength = FOCAL
    camera.frameHeight = FRAME_HEIGHT
    roi = np.zeros((SIZE,SIZE), dtype=bool)
    roi[2:-2,2:-2] = True
    report = {"api": args.api, "size": [SIZE, SIZE], "seeds_per_phase": args.samples, "fine_sigma": 0.,
              "fine_ell": FINE_ELL, "frame_height_mm": FRAME_HEIGHT, "focal_length_mm": FOCAL, "camera_z": CAMERA_Z,
              "pixel_width_at_front": (CAMERA_Z - Z_FRONT[1])*FRAME_HEIGHT/(FOCAL*SIZE),
              "dark_albedo_measure": "linear primary albedo times hit indicator, black background",
              "error_roi": "fixed central 8x8 pixels", "z_boundary": SPLIT, "slab_tolerance": FINE_H,
              "front_z_bounds": Z_FRONT, "rear_z_bounds": Z_REAR, "mesh_asset": MESH.name,
              "material": {"mode": "coupled", "layer_axis": "z", "samples_per_cell": 256, "fine_resolution": FINE_M},
              "cases": {name: {"file": asset.name, "lod": lod, "nodes_per_axis": k, "material_cells_per_axis": m,
                               "geometry_cell_width": FINE_H*(FINE_N-1)/(k-1)} for name, asset, lod, k, m in cases},
              "phases": []}
    arrays = {}
    for idx, phase in enumerate(PHASES):
        offset = tuple(PIXEL_WIDTH * v for v in phase)
        camera.position = f.float3(*offset, CAMERA_Z)
        camera.target = f.float3(*offset, 0.)
        seed = 45157 + idx*82097
        seeds = np.arange(seed, seed+args.samples, dtype=np.uint32)
        dir_z = ray_z(SIZE, SIZE, CAMERA_Z, FOCAL, seeds, frame_height=FRAME_HEIGHT)
        ref = reference(SIZE, SIZE, CAMERA_Z, FOCAL, frame_height=FRAME_HEIGHT, offset=offset)
        hole_pixels = np.array(ref["hole_pixels"]).tolist()
        assert len(hole_pixels) == 2 and all(0. < side < 1. for side in hole_pixels)
        coverage = ref["front"] + ref["rear"]
        phase_output = {"phase_pixels": phase, "camera_offset": offset, "seed_start": seed, "hole_pixels": hole_pixels,
                        "mesh": {"hit_area_px": float(coverage.sum()), "rear_area_px": float(ref["rear"].sum()),
                                 "rear_fraction": float(ref["rear"].sum()/coverage.sum()),
                                 "mean_albedo_on_hits": float(ref["albedo"].sum()/coverage.sum())}, "cases": {}}
        rows = {}
        fine = None
        prev_asset = None
        coarse_depth = None
        for name, asset, level, _, _ in cases:
            print("phase", idx, name, flush=True)
            options = {"sdfLOD": level, "sdfPrimaryAlbedo": True, "sdfPrimaryDistance": True}
            if asset != prev_asset:
                options["sdfFile"] = str(asset)
            prev_asset = asset
            image = capture(app, graph, gp, options, args.samples, seed)
            lit = capture(app, graph, gp, {"sdfPrimaryAlbedo": False, "sdfPrimaryDistance": False}, args.samples, seed)
            maps, stats, influences = measure(image, lit, dir_z, ref, roi)
            if name == "single_filtered" and args.samples >= 256:
                # The fitted Z coefficient carries the two tones in this single material cell.
                # Incorrect hit coordinates can corrupt color while the depths still agree.
                for key, target in (("albedo_in_front_depth_range", FRONT), ("albedo_in_rear_depth_range", REAR)):
                    value = stats[key]
                    if value is None or abs(value - target) > .2:
                        raise RuntimeError(f"Single-cell depth-dependent material check failed: {key}={value}, target={target}")
            if name == "coarse_filtered":
                coarse_depth = image[...,3].copy()
            if name == "coarse_mat16":
                np.testing.assert_array_equal(image[...,3], coarse_depth)
            if name == "fine":
                if args.samples >= 256 and (stats["roi_albedo_rmse_vs_mesh"] > .04 or
                        abs(stats["rear_side_among_hits"] - phase_output["mesh"]["rear_fraction"]) > .03):
                    raise RuntimeError(f"The fine render disagrees with the analytic mesh reference: {stats}")
                fine = maps, stats, influences
            stats["vs_fine"] = compare(maps, stats, influences, *fine, roi)
            phase_output["cases"][name] = stats
            rows[name] = maps
            for key, image_map in maps.items():
                arrays[f"phase{idx}_{name}_{key}"] = image_map
        for key in ("front", "rear", "albedo"):
            arrays[f"phase{idx}_mesh_{key}"] = ref[key]
        if idx == 0:
            display(out, rows, args.samples)
        report["phases"].append(phase_output)
    np.savez_compressed(out/"native-pixels.npz", **arrays)
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out/"metrics.json")


if __name__ == "__main__":
    main()
