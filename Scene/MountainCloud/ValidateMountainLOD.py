"""Compare fixed mountain LODs with paired Monte Carlo rays in a headless Falcor Release.

Run with the Falcor Python bindings and DLLs on PYTHONPATH and PATH, respectively.
Pass --asset to use a previously baked VDB. Each view writes a JSON report and an NPZ
with linear RGB, primary-hit coverage and distance, and mean normal inclination in degrees.
"""

import argparse
import json
from pathlib import Path

import falcor
import numpy as np


SCENE = Path(__file__).resolve().parent
LEVELS = ("fine", "meanOnly", "filtered")
VIEWS = {
    "ridge": ((0.65, 1.9, 6.3), (0.0, 1.08, 0.0)),
    "near": ((0.5, 1.4, 1.8), (0.0, 1.08, 0.0)),
}


def neighborhood_sum(image):
    height, width = image.shape[:2]
    padding = ((1, 1), (1, 1)) + ((0, 0),) * (image.ndim - 2)
    padded = np.pad(image, padding, mode="edge")
    return sum(padded[y:y+height, x:x+width] for y in range(3) for x in range(3))


def pilot_regions(normals):
    # Only pilot rays choose the edge ROI and macro normals. Their seeds never enter the metrics.
    coverage = (normals[..., 3] >= 0).mean(axis=0)
    neighborhood = neighborhood_sum(coverage)
    edge = (neighborhood > 0.0) & (neighborhood < 9.0)
    macro = neighborhood_sum(normals[..., :3].mean(axis=0))
    norm = np.linalg.norm(macro, axis=-1)
    slope_roi = (coverage > 0.9) & (norm > 0.5 * neighborhood)
    macro /= np.maximum(norm[..., None], 1.e-12)
    # This is the key-light direction used by incidentLight() on the mesh branch.
    key = np.array([-0.55, 0.8, 0.3])
    cosine = macro @ (key / np.linalg.norm(key))
    grazing = slope_roi & (cosine >= 0.0) & (cosine <= np.sin(np.deg2rad(20.0)))
    return macro, edge, slope_roi, grazing


def collect(app, graph, gpis, level, normals, seeds):
    gpis.set_properties({"mountainLOD": level, "mountainPrimaryNormals": normals})
    images = []
    for seed in seeds:
        gpis.set_properties({"seed": int(seed)})
        app.frame()
        frame = graph.get_output("GPIS.color").to_numpy().copy()
        if not np.isfinite(frame).all():
            raise RuntimeError(f"Non-finite {level} output at seed {seed}")
        images.append(frame if normals else frame[..., :3])
    return np.asarray(images)


def depth_quantiles(depth):
    # Empirical conditional-on-hit quantiles for each pixel's ray bundle.
    valid = depth >= 0
    ordered = np.sort(np.where(valid, depth, np.inf), axis=0)
    last = np.maximum(valid.sum(axis=0) - 1, 0)
    ranks = np.rint(np.array([0.1, 0.5, 0.9])[:, None, None] * last).astype(np.intp)
    return np.take_along_axis(ordered, ranks, axis=0)


def measure(samples, indices, edge, slope_roi, grazing):
    metrics = {}
    histograms = {}
    reference = samples["fine"]
    masks = {level: data["hit"][indices].mean(axis=0) for level, data in samples.items()}
    depths = {level: depth_quantiles(data["depth"][indices])[:, slope_roi] for level, data in samples.items()}
    for level, data in samples.items():
        angles = data["tilt"][indices][:, slope_roi]
        angles = angles[np.isfinite(angles)]
        if not angles.size:
            raise RuntimeError("The test camera has no interior terrain hits")
        histogram = np.histogram(angles, bins=np.arange(181))[0]
        histograms[level] = histogram / histogram.sum()
    for level in LEVELS[1:]:
        delta = (samples[level]["rgb"][indices] - reference["rgb"][indices]).astype(np.float64)
        n = len(indices)
        rgb_sq = delta.mean(axis=0) ** 2
        # Product of differences from distinct seeds: unbiased for squared difference of
        # expected radiances. Unlike the finite-sample RMSE, it can be slightly negative.
        unbiased = (delta.sum(axis=0)**2 - np.square(delta).sum(axis=0)) / (n * (n - 1))
        cov_diff = masks[level] - masks["fine"]
        common = np.isfinite(depths[level][1]) & np.isfinite(depths["fine"][1])
        metrics[level] = {
            "coverage_mae": float(np.abs(cov_diff).mean()),
            "tilt_wasserstein_degrees": float(np.abs(np.cumsum(histograms[level] - histograms["fine"])).sum()),
            "hdr_rmse": float(np.sqrt(rgb_sq.mean())),
            "hdr_mse_noise_corrected": float(unbiased.mean()),
            "depth_quantile_mae_world": float(np.abs(depths[level][:, common] - depths["fine"][:, common]).mean()),
        }
        if edge.any():
            metrics[level]["silhouette_coverage_mae"] = float(np.abs(cov_diff[edge]).mean())
        if grazing.any():
            metrics[level]["grazing_hdr_rmse"] = float(np.sqrt(rgb_sq[grazing].mean()))
    return metrics


def check_view(app, graph, gpis, view, seeds, pilot_seeds, output):
    eye, target = VIEWS[view]
    app.scene.camera.position = falcor.float3(*eye)
    app.scene.camera.target = falcor.float3(*target)
    pilot = collect(app, graph, gpis, "fine", True, pilot_seeds)
    macro, edge, slope_roi, grazing = pilot_regions(pilot)
    samples = {}
    maps = {"macro_normal": macro, "silhouette_roi": edge, "slope_roi": slope_roi, "grazing_roi": grazing}
    for level in LEVELS:
        image = collect(app, graph, gpis, level, True, seeds)
        depth = image[..., 3]
        hit = depth >= 0
        if np.any(depth[~hit] != -1) or not np.allclose(np.linalg.norm(image[..., :3][hit], axis=-1), 1.0, atol=1.e-4):
            raise RuntimeError("Expected a unit normal and positive distance for hits, and depth -1 for misses")
        cosine = np.einsum("shwc,hwc->shw", image[..., :3], macro)
        tilt = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
        tilt[~hit] = np.nan
        rgb = collect(app, graph, gpis, level, False, seeds)
        samples[level] = {"rgb": rgb, "hit": hit, "tilt": tilt, "depth": depth}
        maps[level + "_rgb"] = rgb.mean(axis=0, dtype=np.float64).astype(np.float32)
        maps[level + "_coverage"] = hit.mean(axis=0).astype(np.float32)
        median_depth = depth_quantiles(depth)[1]
        maps[level + "_depth"] = np.where(np.isfinite(median_depth), median_depth, np.nan)
        # Pixels without a stable macro normal are omitted from the angle map.
        maps[level + "_tilt_deg"] = np.where(
            slope_roi & hit.any(axis=0), np.nansum(tilt, axis=0) / np.maximum(hit.sum(axis=0), 1), np.nan
        ).astype(np.float32)
        print(f"{view}: {level} complete", flush=True)
    np.savez_compressed(output / (view + ".npz"), **maps)
    indices = np.arange(len(seeds))
    metrics = measure(samples, indices, edge, slope_roi, grazing)
    # Paired, delete-one-seed-block jackknife. Pixels are not independent replicates.
    # The pilot ROI and camera are held fixed in all eight leave-one-block-out estimates.
    leave_out = [measure(samples, np.setdiff1d(indices, block), edge, slope_roi, grazing)
                 for block in np.split(indices, 8)]
    differences = {}
    for name, filtered in metrics["filtered"].items():
        diff = filtered - metrics["meanOnly"][name]
        loo = np.asarray([item["filtered"][name] - item["meanOnly"][name] for item in leave_out])
        standard_error = np.sqrt((len(loo)-1) / len(loo) * np.square(loo - loo.mean()).sum())
        half_width = 2.365 * standard_error  # Two-sided 95% t interval, 7 d.f.
        differences[name] = {"estimate": diff, "ci95": [diff - half_width, diff + half_width]}
    return {
        "eye": eye, "target": target, "macro_normal": "3x3 sum of independent fine pilot normals, normalized",
        "depth_metric": "mean absolute error over per-pixel 10th, 50th, 90th hit-distance quantiles in the interior ROI",
        "silhouette_pixels": int(edge.sum()), "slope_pixels": int(slope_roi.sum()), "grazing_pixels": int(grazing.sum()),
        "metrics_vs_fine": metrics, "filtered_minus_mean_only": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--output", type=Path, default=SCENE.parents[1] / "build" / "mountain-lod-validation")
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=80)
    parser.add_argument("--samples", type=int, default=64, help="multiple of 8, at least 16")
    parser.add_argument("--seed", type=int, default=572032)
    parser.add_argument("--view", choices=[*VIEWS, "both"], default="both")
    args = parser.parse_args()
    if args.samples < 16 or args.samples % 8 or min(args.width, args.height) < 1:
        parser.error("Specify a positive resolution and a sample count divisible by eight (at least 16).")
    device = falcor.Device(type=getattr(falcor.DeviceType, args.api))
    if args.asset is None:
        from RenderMountainLOD import prepare_mountain_bake
        args.asset = prepare_mountain_bake()
    args.asset = args.asset.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    app = falcor.Testbed(width=args.width, height=args.height, create_window=False, device=device)
    graph = app.create_render_graph("Mountain LOD validation")
    gpis = graph.create_pass("GPIS", "LatticeGPISPass", {
        "kernelMode": "spatial", "meshFile": str(SCENE / "Ridge.obj"), "mountainGPISFile": str(args.asset),
        "mountainLOD": "fine", "fieldBandSigma": 0, "useRussianRoulette": True, "russianRouletteStartBounce": 3,
    })
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "MountainCloud.pyscene")
    rng = np.random.default_rng(args.seed)
    sample_seeds = rng.choice(2**31, size=args.samples + 16, replace=False)
    pilot_seeds, seeds = sample_seeds[:16], sample_seeds[16:]
    report = {
        "asset": str(args.asset), "backend": args.api, "width": args.width, "height": args.height,
        "paired_seeds": seeds.tolist(), "pilot_seeds": pilot_seeds.tolist(), "fieldBandSigma": 0,
        "russianRouletteStartBounce": 3, "ci_method": "paired delete-one-block jackknife, eight seed blocks",
        "views": {},
    }
    for view in VIEWS if args.view == "both" else [args.view]:
        report["views"][view] = check_view(app, graph, gpis, view, seeds, pilot_seeds, args.output)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
