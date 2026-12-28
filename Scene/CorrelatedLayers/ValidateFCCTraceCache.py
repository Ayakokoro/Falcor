"""Profile and validate sparse FCC piece caching and hierarchical traversal.

    python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --require-close
    python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --width 1024 --timing-only --rounds 2 --frames 31
    python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --scene Iris --filter compact --modes baseline all
    python -B Scene/CorrelatedLayers/ValidateFCCTraceCache.py --width 1024 --modes all wave --require-close

The baseline includes per-realization culling and adaptive mean-grid skipping.
Every round replays the same frame seeds, alternating forward and reverse mode
order. Only the first round reads images back, outside the timed frames.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from Fields import ROOT, SEED
from ValidateFCC import CLOSE, png, summarize
from ValidateFCCSkipping import setup
from ValidateSparseFCC import SCENES, paired, primary_stats


# (fccPieceCache, fccHierarchy, fccPieceBounds, fccWavefront)
MODES = {"baseline": (False, False, False, False), "pieces": (True, False, False, False),
         "hierarchy": (False, True, False, False), "both": (True, True, False, False),
         "bounded": (True, False, True, False), "all": (True, True, True, False), "wave": (True, True, True, True)}
DEFAULT_MODES = [name for name in MODES if name != "wave"]


def profile(app, args):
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

    times = {}
    for name in ("GPIS", "FCCGenerate", "FCCFlags", "FCCPieces", "ReCacheTrace",
                 "FCCCamera", "FCCQueue", "FCCShadow", "FCCContinuation"):
        # Optional events from a previous configuration can survive with all-zero records.
        rows = [v["records"] for k, v in events.items() if k.endswith(f"/{name}/gpu_time") and any(v["records"])]
        if not rows and name not in ("GPIS", "ReCacheTrace"):
            continue
        if len(rows) != 1:
            raise RuntimeError(f"Expected one active {name} event in {list(events)}")
        ms = np.asarray(rows[0], dtype=float)
        if ms.size != args.frames or not np.isfinite(ms).all() or ms.min() < 0:
            raise RuntimeError(f"Invalid {name} times {ms}")
        times[name] = ms.tolist()
    return times


def capture(app, graph, gp, args, stage, mode, readback):
    pieces, hierarchy, bounds, wavefront = MODES[mode]
    primary = stage == "primary"
    settings = dict(fccPieceCache=pieces, fccHierarchy=hierarchy, fccPieceBounds=bounds, fccWavefront=wavefront,
                    fccAdaptive=True, fccRealizationCull=True, maxScatters=args.max_scatters,
                    sdfPrimaryNormals=primary, sdfPrimaryDistance=primary, sdfSunEnabled=not primary,
                    sdfGroundEnabled=not primary, freezeRealization=args.freeze, seed=args.seed)
    gp.set_properties(dict(seed=args.seed ^ 1))
    gp.set_properties(settings)
    props = gp.properties
    for key, value in dict(settings, fccSparse=True, band=args.band, fccTileSize=args.tile_size).items():
        if props.get(key) != value:
            raise RuntimeError(f"Unexpected {key}={props.get(key)}, expected {value}")

    def pixels():
        result = graph.get_output("GPIS.color").to_numpy().reshape(args.height, args.width, 4)
        if not np.isfinite(result).all():
            raise RuntimeError(f"Non-finite pixels for {mode}")
        return result

    app.frame()  # Exclude layout construction and shader compilation.
    first = pixels().copy() if readback else None
    times = profile(app, args)
    # An identical primary preview alone cannot validate reordered rays.
    if ("FCCQueue" in times) != (wavefront and not primary):
        raise RuntimeError(f"Unexpected queue dispatch for {stage}/{mode}")
    samples = None
    if readback:
        gp.set_properties(dict(seed=args.seed ^ 1))
        gp.set_properties(dict(seed=args.seed))
        samples = np.empty((args.spp, *first.shape), dtype=np.float32)
        for image in samples:
            app.frame()
            image[:] = pixels()
        np.testing.assert_array_equal(first, samples[0], err_msg=f"{mode} seed replay failed")
    return settings, times, samples


def add_times(row, times):
    gpu = row.setdefault("gpu_ms_per_spp", {})
    for event, ms in times.items():
        summary = gpu.setdefault(event, dict(raw_ms=[], round_medians_ms=[]))
        summary["raw_ms"].extend(ms)
        summary["round_medians_ms"].append(float(np.median(ms)))
        p10, median, p90 = np.percentile(summary["raw_ms"], [10, 50, 90])
        summary.update(median_ms=float(median), p10_ms=float(p10), p90_ms=float(p90))
    for event in ("GPIS", "ReCacheTrace"):
        if gpu[event]["median_ms"] <= 0:
            raise RuntimeError(f"Missing {event} duration")


def run(args):
    app, graph, gp, params = setup(args)
    tag = f"{args.filter}-{args.width}-{args.seed}-b{args.band:g}-t{args.tile_size}-w{args.warmup}-f{args.frames}-r{args.rounds}"
    if args.max_scatters != 2:
        tag += f"-bounces{args.max_scatters}"
        params["maxScatters"] = args.max_scatters
    if args.stationary:
        tag += "-stationary"
    if args.freeze:
        tag += "-frozen"
        params["freezeRealization"] = True
    if args.modes != DEFAULT_MODES:
        tag += "-" + "-".join(args.modes)
    out = args.out / args.scene / (tag + ("-timing" if args.timing_only else f"-{args.spp}spp"))
    out.mkdir(parents=True, exist_ok=True)
    orders = [args.modes if i % 2 == 0 else args.modes[::-1] for i in range(args.rounds)]
    report = dict(scene=args.scene, width=args.width, height=args.height, spp=None if args.timing_only else args.spp,
                  seed=args.seed, warmup=args.warmup, frames=args.frames, rounds=args.rounds, round_order=orders,
                  stationary_iris=args.stationary, gpu=app.device.info.adapter_name, api=app.device.info.api_name,
                  params=params, paired_tolerance=CLOSE, reference=args.reference)
    arrays, failures = {}, []
    for stage in (("lit",) if args.timing_only else ("primary", "lit")):
        primary = stage == "primary"
        rows = report[stage] = {}
        baseline = None
        for i, modes in enumerate(orders):
            for mode in modes:
                print(args.scene, stage, mode, "round", i + 1, flush=True)
                settings, times, samples = capture(app, graph, gp, args, stage, mode, i == 0 and not args.timing_only)
                row = rows.setdefault(mode, dict(settings=settings))
                add_times(row, times)
                if not args.freeze:
                    row["polynomial_cache_active"] = "FCCPieces" in times
                    row["bernstein_bounds_active"] = row["polynomial_cache_active"] and settings["fccPieceBounds"]
                    if settings["fccPieceCache"] and not row["polynomial_cache_active"]:
                        print("No FCCPieces dispatch, using coefficient traversal.", flush=True)
                print("Median ms/spp", {k: round(float(np.median(v)), 5) for k, v in times.items()}, flush=True)
                if samples is None:
                    continue
                row["replay_exact"] = True
                if primary:
                    row.update(primary_stats(samples, mode, out, arrays))
                    depth, hit = arrays[mode + "_distance"], arrays[mode + "_T"] < 1
                    if mode == args.reference:
                        near, far = (float(depth[hit].min()), float(depth[hit].max())) if hit.any() else (0., 1.)
                        report["distance_preview_range"] = [near, far]
                    preview = np.where(hit, np.clip((far - depth) / max(far - near, 1.e-8), 0., 1.), 0.)
                    png(np.repeat(preview[..., None], 3, axis=-1), out / (mode + "-distance.png"))
                else:
                    row.update(summarize(samples, False, mode, out, arrays))
                if mode == args.reference:
                    baseline = samples
                else:
                    stats = row["paired"] = paired(baseline, samples, primary)
                    if primary:
                        stats["variant_only_hits"] = stats.pop("sparse_only_hits")
                    if not stats["close"]:
                        failures.append(f"{stage}/{mode}")
                    print("Paired", stats, flush=True)
                del samples
            baseline = None
        for mode, row in rows.items():
            gpu = row["gpu_ms_per_spp"]
            if args.reference in rows:
                ref = rows[args.reference]["gpu_ms_per_spp"]
                for name, key in (("GPIS", "speedup"), ("ReCacheTrace", "trace_speedup")):
                    row[key] = ref[name]["median_ms"] / gpu[name]["median_ms"]
            print(stage, mode, "pooled medians", {k: round(v["median_ms"], 5) for k, v in gpu.items()}, flush=True)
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
    parser.add_argument("--stationary", action="store_true", help="Use constant ell=4d for Iris")
    parser.add_argument("--filter", choices=("gaussian", "compact"), default="gaussian")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=DEFAULT_MODES,
                        help="Defaults to the six non-wavefront modes. Use 'all wave' for a paired queue comparison "
                             "against all. Other image comparisons include baseline.")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--tile-size", type=int, default=8)
    parser.add_argument("--band", type=float, default=3.)
    parser.add_argument("--spp", type=int, default=8)
    parser.add_argument("--max-scatters", type=int, choices=range(1, 129), metavar="N", default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1, help="Use an even count to balance mode order")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--freeze", action="store_true", help="Reuse a single realization and its cached data across frames")
    parser.add_argument("--require-close", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "build/FCC/TraceCache")
    args = parser.parse_args()
    if min(args.width, args.spp, args.warmup, args.frames, args.rounds) < 1 or not 0 <= args.seed <= 0xffffffff:
        parser.error("Expected positive dimensions and counts and a uint32 seed")
    if not 1 <= args.tile_size <= 256:
        parser.error("Expected tile size in [1, 256]")
    if not 0 < args.band <= np.finfo(np.float32).max or np.float32(args.band) <= 0:
        parser.error("Band must be positive and finite")
    args.band = float(np.float32(args.band))
    if args.stationary and args.scene != "Iris":
        parser.error("--stationary is an Iris preset")
    args.reference = "all" if set(args.modes) == {"all", "wave"} else "baseline"
    if args.timing_only and args.reference not in args.modes:
        args.reference = None
    args.modes = [m for m in MODES if m in args.modes or m == args.reference]
    if args.require_close and (args.timing_only or len(args.modes) < 2):
        parser.error("--require-close requires a paired image comparison")
    run(args)


if __name__ == "__main__":
    main()
