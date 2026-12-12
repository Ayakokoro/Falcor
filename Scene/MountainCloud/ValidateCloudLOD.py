"""Render the CloudBand GPIS levels with identical camera and lattice seeds.

Run in the Falcor Python environment after baking the VDB and its JSON sidecar.
cloud.npz contains linear images at the render resolution and both evaluation masks.
The second camera approximates parallel incident sunlight using a long lens.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import falcor as f
import numpy as np


SCENE = Path(__file__).resolve().parent
OUTPUT = SCENE.parents[1] / "build/cloud-lod"
LEVELS = ("fine", "point", "average", "isotropic", "directional")
SEED, PILOT_SPP = 572032, 32
FRAME_HEIGHT = 24.
ALBEDO = [.95, .97, .99]
SUN_RGB, SKY = [6.8, 6.1, 5.], .22


def unit(v):
    return v / np.linalg.norm(v)


def corners(meta, prefix):
    lo, hi = (np.asarray(meta[prefix + suffix], dtype=float) for suffix in ("_min", "_max"))
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite([lo, hi])) or np.any(lo >= hi):
        raise ValueError(f"Invalid {prefix} bounds")
    return np.array(list(product(*zip(lo, hi))))


def camera_fit(meta, toward_eye, focal, aspect):
    # Fit the tight density box in both axes, including perspective at its near corners.
    domain, density = corners(meta, "bounds"), corners(meta, "density")
    center = density.mean(axis=0)
    right = unit(np.cross([0., 1., 0.], toward_eye))
    up = np.cross(toward_eye, right)
    delta = density - center
    reach = np.maximum(np.abs(delta @ up), np.abs(delta @ right) / aspect)
    distance = (delta @ toward_eye + 1.06 * reach * 2 * focal / FRAME_HEIGHT).max()
    distance = max(distance, 1.01 * ((domain - center) @ toward_eye).max())
    eye = center + toward_eye * distance
    far = np.linalg.norm(domain - eye, axis=1).max() * 1.0001
    return {"eye": eye.tolist(), "target": center.tolist(), "up": up.tolist(),
            "focal_length_mm": focal, "aspect_ratio": aspect, "frame_height_mm": FRAME_HEIGHT,
            "cdf_far_world": float(far), "frame_height_at_target": float(distance * FRAME_HEIGHT / focal),
            "corner_angle_degrees": float(np.degrees(np.arctan(np.hypot(1., aspect) * FRAME_HEIGHT / (2 * focal))))}


def capture(app, graph, gp, camera, level, count, seed, primary=True):
    cam = app.scene.camera
    cam.position, cam.target, cam.up = (f.float3(*camera[k]) for k in ("eye", "target", "up"))
    cam.aspectRatio = camera["aspect_ratio"]
    cam.focalLength, cam.frameHeight = camera["focal_length_mm"], camera["frame_height_mm"]
    gp.set_properties({"cloudLOD": level, "sdfPrimaryAlbedo": primary,
                       "sdfPrimaryDistance": primary, "seed": seed - 1})
    app.frame()  # upload and warm up shader specializations
    shape = graph.get_output("GPIS.color").to_numpy().shape
    frames = np.empty((count, *shape[:2], 1 if primary else 3), dtype=np.float32)
    start = time.perf_counter()
    for sample in range(count):
        app.frame()
        rgba = graph.get_output("GPIS.color").to_numpy()
        frames[sample] = rgba[..., 3:] if primary else rgba[..., :3]
    elapsed = (time.perf_counter() - start) * 1000 / count
    if not np.isfinite(frames).all():
        raise RuntimeError(f"Non-finite frame in {level}")
    if primary:
        frames = frames[..., 0]
        if np.any((frames < 0) & (frames != -1)) or frames.max() > camera["cdf_far_world"]:
            raise RuntimeError(f"Invalid primary distance in {level}")
    return frames, elapsed


def measure(depth, rgb, shadow, far):
    # For samples with equal weights, integrating the absolute CDF difference up
    # to 'far' is exactly the mean distance between sorted, far-censored samples.
    hit = depth >= 0.
    depth_avg = np.maximum(0., depth).sum(axis=0, dtype=np.float64)
    np.divide(depth_avg, hit.sum(axis=0), out=depth_avg, where=hit.any(axis=0))
    quantiles = np.sort(np.where(hit, depth, far), axis=0)
    samples = {"transmittance": ~hit, "shadow_transmittance": shadow < 0., "rgb": rgb}
    images = {k: v.mean(axis=0, dtype=np.float64) for k, v in samples.items()}
    images["depth"] = depth_avg
    return samples, images, quantiles


def compare(case, reference, roi, shadow_roi, contributions=None):
    samples, maps, depths = case
    ref_samples, ref_maps, ref_depths = reference
    maps["cdf_l1"] = np.abs(depths - ref_depths).mean(axis=0, dtype=np.float64)
    stats = {"first_hit_cdf_l1_world": float(maps["cdf_l1"][roi].mean())}
    for key, values in samples.items():
        mask = shadow_roi if key == "shadow_transmittance" else roi
        error = maps[key] - ref_maps[key]
        mse = (error[mask] ** 2).mean()
        stats[key + "_rmse"] = float(np.sqrt(mse))
        stats[key + "_full_rmse"] = float(np.sqrt(np.mean(error ** 2)))
        # Paired seeds cancel part of the Monte Carlo error. Preserve the sign
        # of the corrected MSE even if the estimated variance exceeds the MSE.
        delta = np.subtract(values[:, mask], ref_samples[key][:, mask], dtype=np.float32)
        bias = delta.var(axis=0, dtype=np.float64, ddof=1).mean() / len(values)
        stats[key + "_mse_noise_corrected"] = float(mse - bias)
        if contributions is not None:
            # Unbiased squared error is the average inner product of residuals
            # from distinct frames. Retain one scalar per seed for paired F/G tests.
            d = delta.reshape(len(values), -1)
            total = d.sum(axis=0, dtype=np.float64)
            cross = np.einsum("ij,j->i", d, total) - np.einsum("ij,ij->i", d, d, dtype=np.float64)
            contributions[key] = cross / ((len(values) - 1) * d.shape[1])
    return stats


def paired_mse_change(fitted, fixed):
    """G minus F, with the same camera and noise seeds. Jackknife over frames."""
    result = {}
    for key in fixed:
        change = fixed[key] - fitted[key]
        n = len(change)
        se = 2 * (n - 1) / (n - 2) * change.std(ddof=1) / np.sqrt(n) if n > 2 else None
        result[key] = {"mse_change": float(change.mean()), "standard_error": None if se is None else float(se)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=OUTPUT / "CloudBand-512-64.vdb")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    parser.add_argument("--width", type=int, default=80)
    parser.add_argument("--height", type=int, default=50)
    parser.add_argument("--samples", type=int, default=512)
    args = parser.parse_args()
    if args.samples < 2 or min(args.width, args.height) < 1:
        parser.error("Expected positive image dimensions and at least two samples per pixel.")
    asset = args.asset.resolve(strict=True)
    meta = json.loads(asset.with_suffix(".json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    aspect = args.width / args.height
    sun = unit(np.array([-.72, .82, .46]))
    camera = camera_fit(meta, unit(np.array([.17, .55, 1.])), 48., aspect)
    shadow_camera = camera_fit(meta, sun, 2400., aspect)
    dev = f.Device(type=getattr(f.DeviceType, args.api))
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=dev)
    graph = app.create_render_graph("Cloud GPIS LOD comparison")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "cloudLODFile": str(asset), "cloudLOD": "fine", "cloudColor": f.float3(*ALBEDO),
        "sdfSkyLighting": True, "sdfSunEnabled": True, "sdfSunDirection": f.float3(*sun),
        "sdfSunIrradiance": f.float3(*SUN_RGB), "sdfSunSkyScale": SKY,
        "useRussianRoulette": True, "russianRouletteStartBounce": 3})
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "MountainCloud.pyscene")

    def mask(view):
        pilot, _ = capture(app, graph, gp, view, "fine", PILOT_SPP, SEED - PILOT_SPP - 1)
        visible = (pilot >= 0.).any(axis=0)
        if not visible.any():
            raise RuntimeError("No cloud hits in the fine-grid pilot. Check the asset bounds and camera.")
        return visible

    roi, shadow_roi = mask(camera), mask(shadow_camera)
    arrays = {"roi": roi, "shadow_roi": shadow_roi}
    report = {"asset": str(asset), "asset_bytes": asset.stat().st_size, "bake": meta,
              "api": args.api, "width": args.width, "height": args.height, "samples_per_pixel": args.samples,
              "first_seed": SEED, "levels": LEVELS, "camera": camera, "shadow_camera": shadow_camera,
              "lighting": {"towards_sun": sun.tolist(), "irradiance": SUN_RGB, "sky_scale": SKY,
                           "albedo": ALBEDO, "roulette_start": 3},
              "roi_pixels": int(roi.sum()), "shadow_roi_pixels": int(shadow_roi.sum()),
              "metrics": "A separate 32-sample fine pilot selects pixels with at least one hit for each camera. "
                         "Transmittance is the fraction of primary misses. Shadow transmittance measures visibility "
                         "from the sun across the whole cloud using a long lens. Depth averages hits only, with 0 "
                         "for no hits. First-hit CDF L1 includes misses up to camera.cdf_far_world. Linear RGB "
                         "includes the sky and multibounce lighting. Full RMSE includes pixels outside the masks. "
                         "Timings include synchronous readback after shader warmup.",
              "cases": {}}
    if meta.get("transmission_samples", 0):
        report["levels"] = (*LEVELS, "calibrated")
        # Older calibrated assets have only F, with no fixed-prior variant.
        if meta.get("average_calibrated", False):
            report["levels"] += ("averageCalibrated",)
    paired = {"calibrated": {}, "averageCalibrated": {}}
    for level in report["levels"]:
        print("Rendering", level, flush=True)
        depth, primary_ms = capture(app, graph, gp, camera, level, args.samples, SEED)
        rgb, lit_ms = capture(app, graph, gp, camera, level, args.samples, SEED, primary=False)
        shadow, shadow_ms = capture(app, graph, gp, shadow_camera, level, args.samples, SEED)
        case = measure(depth, rgb, shadow, camera["cdf_far_world"])
        images = case[1]
        if level == "fine":
            reference = case
        stats = {"primary_ms": primary_ms, "lit_ms": lit_ms, "shadow_ms": shadow_ms,
                 "mean_transmittance": float(images["transmittance"][roi].mean()),
                 "mean_shadow_transmittance": float(images["shadow_transmittance"][shadow_roi].mean()),
                 "mean_rgb": images["rgb"][roi].mean(axis=0).tolist(),
                 "vs_fine": compare(case, reference, roi, shadow_roi, paired.get(level))}
        if level == "averageCalibrated":
            report["paired_noise_corrected_g_minus_f"] = paired_mse_change(paired["calibrated"], paired[level])
        arrays.update({level + "_" + key: image for key, image in images.items()})
        report["cases"][level] = stats
        print(level, stats, flush=True)
        np.savez_compressed(args.output / "cloud.npz", **arrays)
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
