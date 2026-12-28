"""Validate and time FCC traversal on the sixteen-layer Iris field (Release).

    python -B Scene/CorrelatedLayers/ValidateFCC.py
    python -B Scene/CorrelatedLayers/ValidateFCC.py --ratio 8 16 32 --filter compact --lit
    python -B Scene/CorrelatedLayers/ValidateFCC.py --cached-only --size 192 --spp 256 --lit
    python -B Scene/CorrelatedLayers/ValidateFCC.py --varying --ratio 4 --lit --require-close

Direct draws one field per path. Shared direct and cached use the same field
per frame, so only those two can be compared ray by ray. All three use the
same camera and path seeds. Each GPU timing covers the complete GPIS pass.
With --varying, the correlation length goes from ratio to 4*ratio plate
spacings along X. This tests both adjacent scale pairs in one field.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

from Fields import HERE, ROOT, SEED
from Render import iris, png, srgb


METHODS = ("direct", "shared", "cached")
Y = np.array([.2126, .7152, .0722])
DEPTH_RANGE = (5.25, 6.85)  # Common distance range for Iris previews, near to far.
# Shared Direct and Cached may sum cubic contributions in different orders.
# Count isolated near-tangent path divergences instead of hiding them in a mean.
CLOSE = dict(distance=1e-5, normal_component=1e-4, rgb_component=1e-4, max_outlier_fraction=1e-4)


def field_path(ratio, varying=False):
    path = ROOT / "build/March3D/Iris" / f"ell{ratio}" / "Iris.gpis"
    if varying or not path.is_file():
        # Same mean and sigma at all ratios. Each plate occupies four cells.
        path = iris(gap=1. / ratio, count=16, varying=varying)
    header = struct.Struct("<IIf9I11fI")
    with path.open("rb") as stream:
        h = header.unpack(stream.read(header.size))
    ell_shape = (293, 1, 1) if varying else (1, 1, 1)
    if (h[:2] != (0x31535047, 1) or h[3:6] != (293, 293, 4 * 16 + 1)
            or h[6:9] != (1,) * 3 or h[9:12] != ell_shape or h[15] <= 0
            or h[17] != h[16] * (4 if varying else 1)
            or not np.isclose(h[16] / (4 * h[15]), ratio)):
        raise ValueError(f"Unexpected Iris header for ratio={ratio}, varying={varying} in {path}")
    return path


def timings(app, args, method):
    profiler = app.profiler
    profiler.enabled, profiler.paused = True, False
    try:
        for _ in range(args.warmup):
            app.frame()
        # Falcor sets up event lanes on the first frame and reads timestamps
        # one frame late. Readback and CPU image processing stay outside.
        profiler.start_capture(args.frames + 1)
        for _ in range(args.frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
    finally:
        profiler.enabled = False
    result = {}
    for name in ("GPIS", "FCCGenerate"):
        rows = [v["records"] for k, v in events.items() if k.endswith(f"/{name}/gpu_time")]
        if name == "FCCGenerate" and (method != "cached" or args.freeze):
            if rows:
                raise RuntimeError(f"Unexpected FCC generation during {method} timing")
            continue
        if len(rows) != 1:
            raise RuntimeError(f"Expected one {name} GPU event in {list(events)}")
        ms = np.asarray(rows[0], dtype=np.float64)
        if len(ms) != args.frames or not np.isfinite(ms).all() or ms.min() <= 0:
            raise RuntimeError(f"Invalid {name} GPU timings {ms}")
        result[name] = dict(raw_ms=ms.tolist(), median_ms=float(np.median(ms)), mean_ms=float(ms.mean()))
    return result


def render(app, f, path, args, method, primary):
    graph = app.create_render_graph("IrisFCC")
    settings = dict(fccMode="cached" if method == "cached" else "direct", fccFilter=args.filter,
                    marchShared=method == "shared", freezeRealization=args.freeze, seed=args.seed,
                    sdfPrimaryNormals=primary, sdfPrimaryDistance=primary, maxScatters=2,
                    sdfBSDF="lambert", useNEE=False, useMIS=False, sdfGroundEnabled=not primary,
                    sdfSunEnabled=not primary, sdfSkyLighting=not primary, sdfUseSceneEnvMap=False)
    gp = graph.create_pass("GPIS", "ReCacheGPISPass", dict(
        **settings, sdfFile=str(path), sdfGroundHalfExtent=1000., sdfGroundAlbedo=f.float3(.075, .135, .19),
        sdfSunDirection=f.float3(-.63, .68, .6), sdfSunIrradiance=f.float3(7.5, 7.1, 6.9), sdfSunSkyScale=.30))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    props = gp.properties
    for key, expected in settings.items():
        if props.get(key) != expected:
            raise RuntimeError(f"Unexpected {key} value {props.get(key)}, requested {expected}")

    def read():
        app.frame()
        image = graph.get_output("GPIS.color").to_numpy().reshape(args.size, args.size, 4)
        if not np.isfinite(image).all():
            raise RuntimeError(f"Non-finite output from {method}")
        return image

    first = read().copy()
    gpu = timings(app, args, method)
    # Replay sample zero after profiling. Resetting the seed resets mFrame.
    gp.set_properties(dict(seed=args.seed ^ 1))
    gp.set_properties(dict(seed=args.seed))
    samples = np.empty((args.spp, *first.shape), dtype=np.float32)
    for image in samples:
        image[:] = read()
    np.testing.assert_array_equal(samples[0], first, err_msg=f"{method} seed replay failed")
    return samples, dict(gpu_ms_per_spp=gpu, replay_exact=True, settings=settings)


def summarize(samples, primary, method, folder, arrays):
    rgb = samples[..., :3]
    if primary:
        z = samples[..., 3]
        hit = z >= 0
        if not hit.any() or hit.all() or np.any(z[~hit] != -1):
            raise RuntimeError(f"Invalid Iris coverage or miss distances for {method}")
        if not np.allclose(np.linalg.norm(rgb[hit], axis=-1), 1., atol=1e-5):
            raise RuntimeError(f"Non-unit first-hit normals for {method}")
        count = hit.sum(axis=0)
        transmittance = (~hit).mean(axis=0)
        # Mean distance and signed XYZ normals are conditional on a hit.
        # Never-hit pixels are zero and can be masked with T == 1.
        denom = np.maximum(count, 1)
        depth = np.where(hit, z, 0.).sum(axis=0, dtype=np.float64) / denom
        normals = rgb.sum(axis=0, dtype=np.float64, where=hit[..., None]) / denom[..., None]
        arrays[f"{method}_T"] = transmittance
        arrays[f"{method}_distance"] = depth
        arrays[f"{method}_normal"] = normals
        png(srgb(np.repeat(transmittance[..., None], 3, axis=-1)), folder / f"{method}-T.png")
        near, far = DEPTH_RANGE
        preview = np.where(count > 0, (far - depth) / (far - near), 0.)
        png(np.repeat(preview[..., None], 3, axis=-1), folder / f"{method}-distance.png")
        png((.5 + .5 * normals) * (count > 0)[..., None], folder / f"{method}-normal.png")
        values = (~hit).mean(axis=(1, 2))
        stats = dict(hits=int(hit.sum()), mean_hit_distance=float(z[hit].mean(dtype=np.float64)),
                     transmittance=float(values.mean()))
    else:
        mean = rgb.mean(axis=0, dtype=np.float64)
        if mean.min() < 0 or mean.max() <= 0:
            raise RuntimeError(f"Invalid lit result for {method}")
        arrays[f"{method}_rgb"] = mean
        png(srgb(mean / (1. + mean)), folder / f"{method}-lit.png")
        values = rgb.mean(axis=(1, 2), dtype=np.float64) @ Y
        stats = dict(mean_rgb=mean.mean(axis=(0, 1)).tolist(), mean_y=float(values.mean()))
    # A shared realization correlates all the pixels in its frame.
    stats["frame_means"] = values.tolist()
    stats["se"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return stats


def error_stats(delta):
    a = np.abs(delta)
    return dict(mae=float(a.mean()), p99=float(np.percentile(a, 99)), max_abs=float(a.max()))


def compare(shared, cached, primary):
    changed = np.any(shared != cached, axis=-1)
    result = dict(samples=int(changed.size), changed=int(changed.sum()), exact=not changed.any())
    if primary:
        a, b = shared[..., 3] >= 0, cached[..., 3] >= 0
        common = a & b
        if not common.any():
            raise RuntimeError("No paired first hits")
        u, v = shared[common].astype(float), cached[common].astype(float)
        depth = u[:, 3] - v[:, 3]
        result.update(mask_mismatches=int((a != b).sum()), paired_hits=len(u), distance=error_stats(depth))
        u, v = u[:, :3], v[:, :3]
        angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(axis=-1))
        result.update(normal_components=error_stats(u - v), normal_degrees=error_stats(np.degrees(angle)))
        outside = (np.abs(depth) > CLOSE["distance"]) | (np.abs(u - v).max(axis=-1) > CLOSE["normal_component"])
        outliers = result["mask_mismatches"] + int(outside.sum())
    else:
        rgb = shared[..., :3].astype(float) - cached[..., :3]
        result["rgb"] = error_stats(rgb)
        outliers = int((np.abs(rgb).max(axis=-1) > CLOSE["rgb_component"]).sum())
    result.update(outliers=outliers, close=outliers / result["samples"] <= CLOSE["max_outlier_fraction"])
    return result


def validate(app, f, args, ratio):
    path = field_path(ratio, args.varying)
    span = f"{ratio}-{4*ratio}" if args.varying else str(ratio)
    tag = f"{args.filter}-{args.size}-{args.spp}spp-{args.seed}"
    if args.cached_only:
        tag += "-cached"
    folder = args.out / f"ell{span}" / (tag + ("-frozen" if args.freeze else "") + ("-lit" if args.lit else ""))
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(field=str(path), layers=16, ratio=ratio, size=args.size, spp=args.spp, seed=args.seed,
                  filter=args.filter, freeze=args.freeze, warmup=args.warmup, frames=args.frames,
                  gpu=app.device.info.adapter_name, api=app.device.info.api_name, distance_preview_range=DEPTH_RANGE,
                  paired_tolerance=CLOSE)
    arrays = {}
    if args.varying:
        report["ell_profile"] = dict(axis="x", interpolation="log2 smoothstep sampled on a linear grid",
                                     transition=[-.6, .6], ratios=[ratio, 2*ratio, 4*ratio])
    for stage in (("primary", "lit") if args.lit else ("primary",)):
        primary = stage == "primary"
        label = "transmittance" if primary else "mean_y"
        rows = report[stage] = {}
        for method in (("cached",) if args.cached_only else METHODS):
            print("Iris", span, args.filter, stage, method, flush=True)
            samples, row = render(app, f, path, args, method, primary)
            row.update(summarize(samples, primary, method, folder, arrays))
            rows[method] = row
            ms = row["gpu_ms_per_spp"]["GPIS"]["median_ms"]
            print(f"  {label} {row[label]:.7f}, median {ms:.4f} ms/spp", flush=True)
            if method == "shared":
                shared = samples
            elif method == "cached" and not args.cached_only:
                rows["shared_vs_cached"] = compare(shared, samples, primary)
                print("  Paired", rows["shared_vs_cached"], flush=True)
                del shared
            del samples
        if args.cached_only:
            continue
        key = "T" if primary else "rgb"
        delta = arrays[f"cached_{key}"] - arrays[f"direct_{key}"]
        rows["cached_minus_direct"] = {**error_stats(delta), "rmse": float(np.sqrt(np.mean(delta**2))),
                                       label: rows["cached"][label] - rows["direct"][label]}
        medians = {k: rows[k]["gpu_ms_per_spp"]["GPIS"]["median_ms"] for k in METHODS}
        rows["cached_speedup"] = {k: medians[k] / medians["cached"] for k in ("direct", "shared")}
    np.savez_compressed(folder / "means.npz", **arrays)
    output = folder / "report.json"
    output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(output, flush=True)
    if args.require_exact or args.require_close:
        check = "exact" if args.require_exact else "close"
        if any(not report[s]["shared_vs_cached"][check] for s in ("primary", "lit") if s in report):
            raise RuntimeError(f"Shared direct and cached failed the {check} check. See {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ratio", nargs="+", type=int, choices=(4, 8, 16, 32),
                        help="Minimum ell / plate spacing (default 8, or 4 for --varying)")
    parser.add_argument("--varying", action="store_true", help="Smoothly vary ell from ratio to 4*ratio plate spacings")
    parser.add_argument("--filter", choices=("gaussian", "compact"), default="gaussian")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--spp", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--frames", type=int, default=5, help="Timed frames per method and stage")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--freeze", action="store_true", help="Freeze the field, keeping path and camera sampling active")
    parser.add_argument("--lit", action="store_true", help="Also test two Lambertian scattering events under sun and sky")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--require-exact", action="store_true", help="Fail if any paired sample differs")
    modes.add_argument("--require-close", action="store_true",
                       help="Allow at most 0.01%% outliers (hit mismatch, depth > 1e-5, normal or RGB component > 1e-4)")
    modes.add_argument("--cached-only", action="store_true", help="Render just the cached sequence, e.g. for higher spp")
    parser.add_argument("--out", type=Path, default=ROOT / "build/FCC")
    args = parser.parse_args()
    if args.ratio is None:
        args.ratio = [4 if args.varying else 8]
    if min(args.size, args.spp, args.warmup, args.frames) < 1 or not 0 <= args.seed <= 0xffffffff:
        parser.error("Expected positive dimensions and sample counts and a uint32 seed")

    release = ROOT / "build/windows-vs2022/bin/Release"
    os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(release / "python"))
    dll_directory = os.add_dll_directory(str(release))  # Keep DLL search path alive.
    import falcor as f

    app = f.Testbed(width=args.size, height=args.size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE / "Iris.pyscene")
    app.scene.camera.aspectRatio = 1.
    app.scene.camera.frameHeight = 36.
    app.scene.camera.focalLength = 92.
    for ratio in args.ratio:
        validate(app, f, args, ratio)


if __name__ == "__main__":
    main()
