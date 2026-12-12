"""Compare the textured mountain at 512 and 64 SDF nodes per axis.

Run in the Falcor Python environment. The default asset is baked once with
MeshSDFBake. Pass --asset to reuse a copy of the same two-level bake.
Images in the NPZ files are linear, with no display transform or resampling.
Use --coarse-material mean to repeat the geometry comparison with area-averaged
coarse albedo. This keeps the same coupled fine reference and sample sequence.
Use --sun for a shadowed directional light. Azimuth is measured from +Z
towards +X, and elevation above the horizontal plane towards +Y.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time

import falcor as f
import numpy as np


SCENE = Path(__file__).resolve().parent
ROOT = SCENE.parents[1]
OUTPUT = ROOT / "build/mountain-512-64"
# Keep the original XYZ bake available as a fixed reference for comparisons.
ASSET = OUTPUT / "ridge-512-64-xyz-cov.vdb"
BAKE = ["--resolution", "512", "--fit-lod", "--coarse-resolution", "64",
        "--fine-amplitude", "0.004", "--fine-correlation-length", "0.055", "--spatial-fit",
        "--material", "--material-resolution", "511", "--coarse-material-resolution", "63",
        "--material-layer-axis", "xyz", "--samples-per-cell", "64"]
VIEWS = {"ridge": ((1.2, 4.6, 12.5), (0., .78, 0.)),
         "near": ((.65, 1.9, 6.3), (0., 1.08, 0.))}
LEVELS = {"fine": ("fine", False, "coupled"), "meanOnly": ("meanOnly", False, "coupled"),
          "isotropic": ("filtered", False, "coupled"), "filtered": ("filtered", True, "coupled"),
          "meanMaterial": ("filtered", True, "mean")}
FOCAL, FRAME_HEIGHT = 43., 24.
SEED = 572032


def capture(app, graph, gp, mode, primary, count, seed):
    lod, directional, material = mode
    gp.set_properties({"sdfLOD": lod, "sdfDirectionalKernel": directional,
                       "sdfMaterialMode": material,
                       "sdfPrimaryAlbedo": primary, "sdfPrimaryDistance": primary, "seed": seed - 1})
    app.frame()  # shader warmup and texture upload, then the pass advances the seed
    texture = graph.get_output("GPIS.color")
    # Keep 16 independent equal-size blocks for paired variance estimates. Memory
    # usage is independent of spp. Store hit counts separately from hit distance.
    height, width, _ = texture.to_numpy().shape
    data = np.zeros((16, height, width, 5 if primary else 3), dtype=np.float64)
    start = time.perf_counter()
    for i in range(count):
        app.frame()
        frame = graph.get_output("GPIS.color").to_numpy()
        block = data[i // (count // 16)]
        block[..., :3] += frame[..., :3]
        if primary:
            depth = frame[..., 3]
            hit = depth >= 0.
            if np.any(depth[~hit] != -1.):
                raise RuntimeError(f"Invalid miss distance in {mode}")
            block[..., 3] += hit
            block[..., 4] += np.maximum(0., depth)
    ms = (time.perf_counter() - start) * 1000 / count
    data /= count // 16
    if not np.isfinite(data).all():
        raise RuntimeError(f"Non-finite frame in {mode}")
    if primary and np.any((data[..., :3] < 0.) | (data[..., :3] > 1.)):
        raise RuntimeError(f"Invalid albedo in {mode}")
    return data, ms


def maps(primary, lighting):
    avg = primary.mean(axis=0)
    coverage = avg[..., 3]
    return {"rgb": lighting.mean(axis=0), "albedo": avg[..., :3], "coverage": coverage,
            "depth": np.divide(avg[..., 4], coverage, out=np.zeros_like(coverage), where=coverage > 0.)}


def compare(level, ref, lit, fine_lit, roi, edge):
    def rmse(delta):
        return float(np.sqrt(np.mean(delta ** 2)))

    rgb = level["rgb"] - ref["rgb"]
    albedo = level["albedo"] - ref["albedo"]
    coverage = np.abs(level["coverage"] - ref["coverage"])
    common = roi & (level["coverage"] > 0.) & (ref["coverage"] > 0.)
    # Subtract the variance of the paired sample mean, not the variance of
    # two independent estimates. Keep signed MSE even if close to zero.
    delta = lit[..., :3] - fine_lit[..., :3]
    bias = delta.var(axis=0, dtype=np.float64, ddof=1) / len(delta)
    return {"hdr_rmse": rmse(rgb), "terrain_hdr_rmse": rmse(rgb[roi]),
            "terrain_relative_hdr_rmse": rmse(rgb[roi]) / rmse(ref["rgb"][roi]),
            "terrain_mean_rgb": level["rgb"][roi].mean(axis=0).tolist(),
            "terrain_hdr_mse_noise_corrected": float((rgb**2 - bias)[roi].mean()),
            "albedo_rmse": rmse(albedo), "terrain_albedo_rmse": rmse(albedo[roi]),
            "coverage_mae": float(coverage.mean()), "edge_coverage_mae": float(coverage[edge].mean()),
            "terrain_mean_hit_depth_mae": float(np.abs(level["depth"] - ref["depth"])[common].mean())}


def paired_rmse_difference(candidate, control):
    # Each block uses the same seeds for every variant. A block jackknife
    # accounts for correlation between pixels from the same frame.
    def score(x):
        return np.sqrt(np.mean(x**2, axis=(-2, -1)))

    def leave_one_out(d):
        return score((d.sum(axis=0) - d) / (len(d) - 1))

    loo = leave_one_out(candidate) - leave_one_out(control)
    return {"estimate": float(score(candidate.mean(axis=0)) - score(control.mean(axis=0))),
            "jackknife_se": float(loo.std() * np.sqrt(len(loo) - 1))}


def render_view(app, graph, gp, name, levels, args):
    eye, target = VIEWS[name]
    camera = app.scene.camera
    camera.position, camera.target = f.float3(*eye), f.float3(*target)
    camera.up = f.float3(0., 1., 0.)
    camera.aspectRatio = args.width / args.height
    camera.focalLength, camera.frameHeight = FOCAL, FRAME_HEIGHT
    pixel_width = np.linalg.norm(np.subtract(eye, target)) * FRAME_HEIGHT / (FOCAL * args.height)
    # Independent fine-grid rays choose a foreground mask and silhouette.
    pilot, _ = capture(app, graph, gp, levels["fine"], True, 32, SEED - 40)
    cover = pilot[..., 3].mean(axis=0)
    roi, edge = cover >= .5, (cover > 0.) & (cover < 1.)
    if not roi.any() or not edge.any():
        raise RuntimeError(f"Empty mountain or silhouette in {name}")
    arrays = {"terrain": roi, "edge": edge}
    view = {"eye": eye, "target": target, "pixel_width_at_target": float(pixel_width),
            "coarse_cell_pixels_at_target": float((8.32 / 63) / pixel_width),
            "terrain_pixels": int(roi.sum()), "edge_pixels": int(edge.sum()), "cases": {}}
    errors = {}
    for mode, config in levels.items():
        primary, primary_ms = capture(app, graph, gp, config, True, args.samples, SEED)
        lighting, lit_ms = capture(app, graph, gp, config, False, args.samples, SEED)
        images = maps(primary, lighting)
        arrays.update({mode + "_" + key: image for key, image in images.items()})
        stats = {"hit_area_px": float(images["coverage"].sum()), "primary_ms": primary_ms, "lit_ms": lit_ms}
        if mode == "fine":
            ref, fine_lit = images, lighting
        else:
            stats["vs_fine"] = compare(images, ref, lighting, fine_lit, roi, edge)
            errors[mode] = (lighting - fine_lit)[:, roi, :]
        if mode == "meanMaterial":
            for key in ("coverage", "depth"):
                np.testing.assert_array_equal(images[key], arrays["filtered_" + key])
        view["cases"][mode] = stats
        print(name, mode, stats, flush=True)
    view["terrain_hdr_rmse_differences"] = {
        "filtered_minus_" + key: paired_rmse_difference(errors["filtered"], delta)
        for key, delta in errors.items() if key != "filtered"}
    np.savez_compressed(args.output / (name + ".npz"), **arrays)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=ASSET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--coarse-material", choices=["coupled", "mean"], default="coupled")
    parser.add_argument("--sun", action="store_true", help="Use a directional sun with dim sky fill.")
    parser.add_argument("--sun-elevation", type=float, default=21., help="Sun elevation in degrees.")
    parser.add_argument("--sun-azimuth", type=float, default=-75., help="Azimuth in degrees from +Z towards +X.")
    parser.add_argument("--sun-irradiance", type=float, nargs=3, default=[6.8, 6.1, 5.], metavar=("R", "G", "B"))
    parser.add_argument("--sky-scale", type=float, default=.22, help="Sky strength in sun mode.")
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=60)
    parser.add_argument("--samples", type=int, default=2048)
    args = parser.parse_args()
    if args.samples < 16 or args.samples % 16 or min(args.width, args.height) < 1:
        parser.error("Expected a positive resolution and a positive multiple of 16 samples per pixel.")
    levels = LEVELS.copy()
    if args.coarse_material == "mean":
        del levels["meanMaterial"]
        for key in ("meanOnly", "isotropic", "filtered"):
            levels[key] = (*levels[key][:2], "mean")
    if args.output is None:
        args.output = OUTPUT / "sun" if args.sun else OUTPUT
        if args.coarse_material == "mean":
            args.output /= "mean-material"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.asset == ASSET and not ASSET.is_file():
        ASSET.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ROOT / "build/windows-vs2022/bin/Release/MeshSDFBake.exe", SCENE / "Ridge.obj", ASSET, *BAKE],
                       check=True)
    asset = args.asset.resolve(strict=True)
    device = f.Device(type=getattr(f.DeviceType, args.api))
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=device)
    graph = app.create_render_graph("Mountain SDF LOD comparison")
    settings = {"sdfFile": str(asset), "sdfLOD": "fine", "sdfMaterialMode": "coupled",
                "sdfSkyLighting": True, "useRussianRoulette": True, "russianRouletteStartBounce": 3}
    lighting = "Mountain sky and distant key, Russian roulette after 3 hits"
    if args.sun:
        elevation, azimuth = np.deg2rad([args.sun_elevation, args.sun_azimuth])
        toward_sun = [np.cos(elevation) * np.sin(azimuth), np.sin(elevation), np.cos(elevation) * np.cos(azimuth)]
        settings.update(sdfSunEnabled=True, sdfSunDirection=f.float3(*toward_sun),
                        sdfSunIrradiance=f.float3(*args.sun_irradiance), sdfSunSkyScale=args.sky_scale)
        lighting = {"type": "directional", "elevation_deg": args.sun_elevation, "azimuth_deg": args.sun_azimuth,
                    "towards_sun": toward_sun, "irradiance": args.sun_irradiance, "sky_scale": args.sky_scale,
                    "visibility": "conditioned GPIS shadow ray at each diffuse hit", "roulette_start": 3}
    gp = graph.create_pass("GPIS", "LatticeGPISPass", settings)
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "MountainCloud.pyscene")
    report = {"asset": str(asset), "asset_bytes": asset.stat().st_size, "bake_options": BAKE, "levels": levels,
              "api": args.api, "width": args.width, "height": args.height, "samples_per_pixel": args.samples,
              "first_seed": SEED, "focal_length_mm": FOCAL, "frame_height_mm": FRAME_HEIGHT,
              "lighting": lighting,
              "metrics": "Linear RGB. Misses are black for albedo, sky for radiance. An independent 32-sample fine "
                         "pilot selects >=50% coverage for terrain and partial coverage for edges. Depth in world units "
                         "is averaged over hits only. Timings include per-frame readback after one warmup. "
                         "Jackknife standard errors use 16 equal-size paired seed blocks.",
              "views": {}}
    for name in VIEWS:
        report["views"][name] = render_view(app, graph, gp, name, levels, args)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
