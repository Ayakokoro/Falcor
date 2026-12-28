"""Compare sparse FCC skipping against the same sparse field with both tests off.

    python -B Scene/CorrelatedLayers/ValidateFCCSkipping.py --require-close
    python -B Scene/CorrelatedLayers/ValidateFCCSkipping.py --scene Iris --tile-size 4 --filter compact
    python -B Scene/CorrelatedLayers/ValidateFCCSkipping.py --scene ChessSet --timing-only --modes baseline both

By default, replay primary distance and signed normals, then GGX lighting
(Lambert for Iris). Timing-only profiles lit frames without image readback.
The static sigma band and tile size stay fixed for all variants.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from Fields import HERE, ROOT, SEED, falcor
from ValidateFCC import CLOSE, field_path, png, summarize
from ValidateSparseFCC import SCENES, paired, primary_stats


# (fccRealizationCull, fccAdaptive)
MODES = {"baseline": (False, False), "cull": (True, False), "adaptive": (False, True), "both": (True, True)}


def setup(args):
    iris = args.scene == "Iris"
    if iris:
        folder, field = HERE, field_path(4, varying=not args.stationary)
        aspect, sun, light, ground, extent = 1., (-.63, .68, .6), (7.5, 7.1, 6.9), (.075, .135, .19), 1000.
    else:
        folder = ROOT / "Scene" / args.scene
        field = (folder / (args.scene + ".gpis")).resolve(strict=True)
        aspect, sun, light, ground, extent = SCENES[args.scene]
    args.height = max(1, round(args.width / aspect))
    f = falcor()
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / (args.scene + ".pyscene"))
    app.scene.camera.aspectRatio = args.width / args.height
    if iris:
        app.scene.camera.frameHeight, app.scene.camera.focalLength = 36., 92.
    graph = app.create_render_graph("FCCSkipping")
    params = dict(sdfFile=str(field), fccMode="cached", fccFilter=args.filter, fccSparse=True, fccTileSize=args.tile_size,
                  band=args.band, seed=args.seed, freezeRealization=False, maxScatters=2, sdfBSDF="lambert" if iris else "ggx",
                  useNEE=not iris, useMIS=not iris, sdfUseSceneEnvMap=not iris, sdfSkyLighting=True, sdfSunSkyScale=.3 if iris else 1.)
    gp = graph.create_pass("GPIS", "ReCacheGPISPass", dict(
        **params, sdfSunDirection=f.float3(*sun), sdfSunIrradiance=f.float3(*light),
        sdfGroundHalfExtent=extent, sdfGroundAlbedo=f.float3(*ground)))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    return app, graph, gp, params


def timings(app, args):
    profiler = app.profiler
    profiler.enabled, profiler.paused = True, False
    try:
        for _ in range(args.warmup):
            app.frame()
        # Falcor reads timestamps one frame late.
        profiler.start_capture(args.frames + 1)
        for _ in range(args.frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
    finally:
        profiler.enabled = False
    gpu = {}
    for name in ("GPIS", "FCCGenerate", "FCCFlags", "ReCacheTrace"):
        rows = [v["records"] for k, v in events.items() if k.endswith(f"/{name}/gpu_time")]
        if not rows and name == "FCCFlags":
            continue
        if len(rows) != 1:
            raise RuntimeError(f"Expected one {name} event in {list(events)}")
        ms = np.asarray(rows[0], dtype=float)
        if ms.size != args.frames or not np.isfinite(ms).all() or ms.min() < 0:
            raise RuntimeError(f"Invalid {name} times {ms}")
        gpu[name] = dict(raw_ms=ms.tolist(), median_ms=float(np.median(ms)))
    if gpu["GPIS"]["median_ms"] <= 0:
        raise RuntimeError("Missing pass duration")
    return gpu


def capture(app, graph, gp, args, primary, mode):
    cull, adaptive = MODES[mode]
    settings = dict(fccRealizationCull=cull, fccAdaptive=adaptive, fccPieceCache=False, fccHierarchy=False,
                    seed=args.seed, sdfPrimaryNormals=primary,
                    sdfPrimaryDistance=primary, sdfGroundEnabled=not primary, sdfSunEnabled=not primary)
    # Start each profile from the same path and realization, including baseline.
    gp.set_properties(dict(seed=args.seed ^ 1))
    gp.set_properties(settings)
    props = gp.properties
    for key, value in dict(settings, fccSparse=True, fccTileSize=args.tile_size, band=args.band).items():
        if props.get(key) != value:
            raise RuntimeError(f"Unexpected {key}={props.get(key)}, expected {value}")

    def pixels():
        image = graph.get_output("GPIS.color").to_numpy().reshape(args.height, args.width, 4)
        if not np.isfinite(image).all():
            raise RuntimeError(f"Non-finite pixels for {mode}")
        return image

    app.frame()  # Allocate the layout and compile shaders outside the capture.
    first = None if args.timing_only else pixels().copy()
    row = dict(settings=settings, gpu_ms_per_spp=timings(app, args))
    if args.timing_only:
        return None, row
    gp.set_properties(dict(seed=args.seed ^ 1))
    gp.set_properties(dict(seed=args.seed))
    samples = np.empty((args.spp, *first.shape), dtype=np.float32)
    for image in samples:
        app.frame()
        image[:] = pixels()
    np.testing.assert_array_equal(first, samples[0], err_msg=f"{mode} seed replay failed")
    row["replay_exact"] = True
    return samples, row


def run(args):
    app, graph, gp, params = setup(args)
    tag = f"{args.filter}-{args.width}-{args.seed}-b{args.band:g}-t{args.tile_size}-w{args.warmup}-f{args.frames}"
    if args.stationary:
        tag += "-stationary"
    if args.modes != list(MODES):
        tag += "-" + "-".join(args.modes)
    out = args.out / args.scene / (tag + ("-timing" if args.timing_only else f"-{args.spp}spp"))
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scene=args.scene, width=args.width, height=args.height, spp=None if args.timing_only else args.spp,
                  seed=args.seed, warmup=args.warmup, frames=args.frames, stationary_iris=args.stationary,
                  gpu=app.device.info.adapter_name, api=app.device.info.api_name, params=params, paired_tolerance=CLOSE,
                  reference="baseline" if "baseline" in args.modes else None)
    arrays, failures = {}, []
    for stage in (("lit",) if args.timing_only else ("primary", "lit")):
        primary = stage == "primary"
        rows = report[stage] = {}
        baseline = None
        for mode in args.modes:
            print(args.scene, stage, mode, "band", args.band, "tile", args.tile_size, flush=True)
            samples, row = capture(app, graph, gp, args, primary, mode)
            rows[mode] = row
            ms = {k: v["median_ms"] for k, v in row["gpu_ms_per_spp"].items()}
            if "baseline" in rows:
                row["speedup"] = rows["baseline"]["gpu_ms_per_spp"]["GPIS"]["median_ms"] / ms["GPIS"]
            print("Median ms/spp", ms, "speedup", row.get("speedup"), flush=True)
            if args.timing_only:
                continue
            if primary:
                row.update(primary_stats(samples, mode, out, arrays))
                depth, hit = arrays[mode + "_distance"], arrays[mode + "_T"] < 1
                if mode == "baseline":
                    near, far = (float(depth[hit].min()), float(depth[hit].max())) if hit.any() else (0., 1.)
                    report["distance_preview_range"] = [near, far]
                preview = np.where(hit, np.clip((far - depth) / max(far - near, 1.e-8), 0., 1.), 0.)
                png(np.repeat(preview[..., None], 3, axis=-1), out / (mode + "-distance.png"))
            else:
                row.update(summarize(samples, False, mode, out, arrays))
            if mode == "baseline":
                baseline = samples
            else:
                stats = row["paired"] = paired(baseline, samples, primary)
                if primary:
                    stats["variant_only_hits"] = stats.pop("sparse_only_hits")
                if not stats["close"]:
                    failures.append(f"{stage}/{mode}")
                print("Paired", stats, flush=True)
            del samples
    if arrays:
        np.savez_compressed(out / "means.npz", **arrays)
    path = out / "report.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(path, flush=True)
    if args.require_close and failures:
        raise RuntimeError(f"Exceeded paired tolerances in {failures}. See {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=("Iris", *SCENES), default="DragonGPIS")
    parser.add_argument("--stationary", action="store_true", help="Use Iris ell=4d instead of the 4d to 16d profile")
    parser.add_argument("--filter", choices=("gaussian", "compact"), default="gaussian")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES),
                        help="Image comparisons always include baseline. Timing-only runs exactly the selected modes.")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--tile-size", type=int, default=8)
    parser.add_argument("--band", type=float, default=3.)
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--require-close", action="store_true", help="Apply ValidateFCC tolerances to paired samples")
    parser.add_argument("--out", type=Path, default=ROOT / "build/FCC/Skipping")
    args = parser.parse_args()
    if min(args.width, args.spp, args.warmup, args.frames) < 1 or not 0 <= args.seed <= 0xffffffff:
        parser.error("Expected positive dimensions and counts and a uint32 seed")
    if not 1 <= args.tile_size <= 256:
        parser.error("Expected tile size in [1, 256]")
    if not 0 < args.band <= np.finfo(np.float32).max or np.float32(args.band) <= 0:
        parser.error("Band must be positive and finite")
    args.band = float(np.float32(args.band))
    if args.stationary and args.scene != "Iris":
        parser.error("--stationary is an Iris preset")
    args.modes = [m for m in MODES if m in args.modes or (m == "baseline" and not args.timing_only)]
    if args.require_close and (args.timing_only or len(args.modes) < 2):
        parser.error("--require-close requires a paired image comparison")
    run(args)


if __name__ == "__main__":
    main()
