"""Sweep ray lattice spacing at fixed GPIS cloud fields. See CloudLOD.md."""
import argparse
import json
from pathlib import Path

import falcor as f
import numpy as np

from RenderSunrise import write_png
from ValidateCloudLOD import ALBEDO, SCENE, SEED, SKY, SUN_RGB, camera_fit, capture, unit


OUT = SCENE.parents[1] / "build/cloud-spacing"
BASE = .5


def compare(a, ref, mask):
    # Same seed for both spacings. Different knots imply different realizations.
    # Estimate squared bias by subtracting the sampling variance of the paired difference.
    d = np.subtract(a[:, mask], ref[:, mask], dtype=np.float32)
    per_frame = d.reshape(len(a), -1).mean(1, dtype=np.float64)
    mse = (d.mean(0, dtype=np.float64)**2).mean()
    sampling = d.var(0, ddof=1, dtype=np.float64).mean()/len(a)
    return {"bias": float(per_frame.mean()), "se": float(per_frame.std(ddof=1)/np.sqrt(len(a))),
            "rmse": float(np.sqrt(mse)), "corrected_mse": float(mse-sampling)}


def time_pass(app, gp, ratios):
    # No readbacks. Repeat in reverse order to limit clock drift.
    p = app.profiler
    p.enabled = True
    p.paused = False
    result = {}
    for key, primary in [("primary_ms", True), ("lit_ms", False)]:
        for ratio in ratios + ratios[::-1]:
            gp.set_properties({"latticeSpacingInEll": ratio, "sdfPrimaryAlbedo": primary,
                               "sdfPrimaryDistance": primary, "seed": SEED})
            for _ in range(10):
                app.frame()
            p.start_capture(49)
            for _ in range(49):
                app.frame()
            events = p.end_capture()["events"]
            records = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
            if not records or not np.all(np.isfinite(records)) or min(records) <= 0:
                raise RuntimeError("Invalid GPU timestamps")
            result.setdefault(ratio, {}).setdefault(key, []).extend(records)
    p.enabled = False
    return {r: {k: float(np.median(v)) for k, v in items.items()} for r, items in result.items()}


def save_image(path, linear):
    value = np.maximum(linear, 0.)
    rgb = (value / (1. + value))**(1./2.2)
    write_png(path, np.rint(255 * rgb).astype(np.uint8))


def write_report(out, report):
    data = json.dumps(report, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(data, encoding="utf8")
    html = (SCENE / "CloudSpacing.html.in").read_text(encoding="utf8")
    (out / "compare.html").write_text(html.replace("__REPORT__", data), encoding="utf8")


def validate(args):
    asset = args.asset.resolve(strict=True)
    meta = json.loads(asset.with_suffix(".json").read_text(encoding="utf8"))
    if "min_ell" not in meta or not np.isclose(meta["lattice_spacing"], BASE*meta["min_ell"]):
        raise ValueError("Rebake with the current CloudGPISBake so calibration uses 0.5 times the shortest length")
    aspect = args.width / args.height
    sun = unit(np.array([-.72, .82, .46]))
    camera = camera_fit(meta, unit(np.array([.17, .55, 1.])), 48., aspect)
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("Cloud noise spacing")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "cloudLODFile": str(asset), "cloudLOD": "fine", "cloudColor": f.float3(*ALBEDO),
        "sdfSkyLighting": True, "sdfSunEnabled": True, "sdfSunDirection": f.float3(*sun),
        "sdfSunIrradiance": f.float3(*SUN_RGB), "sdfSunSkyScale": SKY,
        "useRussianRoulette": True, "russianRouletteStartBounce": 3})
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "MountainCloud.pyscene")
    pilot, _ = capture(app, graph, gp, camera, "fine", 64, SEED-100)
    mask = (pilot >= 0).any(axis=0)
    if not mask.any():
        raise RuntimeError("The camera missed the cloud")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    report = {"asset": meta, "camera": camera, "width": args.width, "height": args.height,
              "roi": int(mask.sum()), "transmission_spp": args.samples, "rgb_spp": args.lit_samples,
              "seed": SEED, "levels": {}}
    images = {"mask": mask}
    fine = None
    for level in args.levels:
        stats = report["levels"][level] = {}
        n = meta["fine_resolution" if level == "fine" else "coarse_resolution"]
        h = (meta["bounds_max"][0]-meta["bounds_min"][0])/(n-1)
        for ratio in args.ratios:
            gp.set_properties({"latticeSpacingInEll": ratio})
            depth, _ = capture(app, graph, gp, camera, level, args.samples, SEED)
            rgb, _ = capture(app, graph, gp, camera, level, args.lit_samples, SEED, primary=False)
            data = {"transmission": depth < 0, "rgb": rgb}
            if ratio == BASE:
                ref = data
                if level == "fine":
                    fine = data
            t = data["transmission"][:, mask].mean(1)
            color = rgb.mean(0, dtype=np.float64)
            spacing = ratio * meta["min_ell"]
            item = stats[str(ratio)] = {
                "resolution": n, "voxel_width": h, "spacing": spacing, "intervals_per_voxel": h / spacing,
                "mean_t": float(t.mean()), "mean_rgb": color[mask].mean(0).tolist(),
                "vs_same_lod": {k: compare(a, ref[k], mask) for k, a in data.items()}}
            if fine is not None:
                item["vs_fine"] = {k: compare(a, fine[k], mask) for k, a in data.items()}
            print(level, ratio, "T", round(t.mean(), 6), "RGB", color[mask].mean(0).round(4),
                  "bias", round(item["vs_same_lod"]["transmission"]["bias"], 5), flush=True)
            name = f"{level}-{ratio}"
            images[name + "-rgb"] = color
            images[name + "-T"] = data["transmission"].mean(0)
            save_image(out / (name + ".png"), color)
        times = time_pass(app, gp, args.ratios)
        for ratio, time in times.items():
            stats[str(ratio)].update(time)
        print(level, "GPU", times, flush=True)
        write_report(out, report)
        np.savez_compressed(out / "images.npz", **images)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, default=OUT/"CloudBand-512-64.vdb")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=40)
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--lit-samples", type=int, default=512)
    p.add_argument("--ratios", type=float, nargs="+", default=[BASE, .75, 1., 1.5, 2., 2.5])
    p.add_argument("--levels", nargs="+", default=["fine", "average", "calibrated"])
    args = p.parse_args()
    if min(args.width, args.height, args.samples, args.lit_samples) < 2:
        p.error("Use dimensions and sample counts of at least two")
    args.ratios = list(dict.fromkeys([BASE] + args.ratios))
    validate(args)
