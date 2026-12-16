"""Profile the unified Sunrise clipmap from the Falcor root in the Release Python environment.

    python -B Scene/MountainCloud/BenchmarkSunrise.py mountain
    python -B Scene/MountainCloud/BenchmarkSunrise.py cloud
    python -B Scene/MountainCloud/BenchmarkSunrise.py cloud --cloud-length 0.0065

Run one case per process. Both assets define the shared grid even when one field is disabled.
Use --node-sigma 0 for ordinary octree traversal without adaptive node jumps, or
--compare-nodes for an interleaved full-lighting comparison against that traversal.
"""
import argparse
import json
import time
from pathlib import Path

import falcor as f
import numpy as np

from RenderSunrise import ASSETS, SCENE, sunrise_graph

SEED = 20261024
COUNTERS = ("visits", "profiles", "skip2", "skip4", "nodeTests", "jumps", "planes", "birthJumps")


def capture_ms(app, frames):
    profiler = app.profiler
    profiler.enabled, profiler.paused = True, False
    for _ in range(5):
        app.frame()
    profiler.start_capture(frames + 1)
    for _ in range(frames + 1):
        app.frame()
    events = profiler.end_capture()["events"]
    profiler.enabled = False
    samples, = [e["records"] for key, e in events.items() if key.endswith("/GPIS/gpu_time")]
    if len(samples) != frames or min(samples) <= 0 or not np.isfinite(samples).all():
        raise RuntimeError(f"Unexpected GPU profile: {samples}")
    return list(map(float, samples))


def run(args):
    width, height = args.width, args.width * 9 // 16
    folder = args.output / f"{width}x{height}" / f"{args.case}-ell{args.cloud_length:g}-node{args.node_sigma:g}"
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    app = f.Testbed(width=width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = sunrise_graph(graph=app.create_render_graph("SunriseSpeed"), resolution=129, levels=3,
                          budget=0., band=3., node_sigma=args.node_sigma, seed=SEED)
    gp = graph.get_pass("GPIS")
    gp.set_properties(dict(surfaceEnabled=args.case != "cloud", cloudEnabled=args.case != "mountain",
                           cloudCorrelationLength=args.cloud_length, latticeSpacingInEll=.5, kernelRadiusInEll=3.,
                           sdfPrimaryNormals=True))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "Sunrise.pyscene")
    app.scene.camera.aspectRatio = width / height

    def output(name):
        return graph.get_output("GPIS." + name).to_numpy().reshape(height, width, 4).copy()

    app.frame()  # Zero update budget builds every level before the first sample.
    output("color")  # Wait for the first dispatch, including compilation and upload.
    keys = ("surfaceEnabled", "cloudEnabled", "correlationLength", "cloudCorrelationLength", "amplitude",
            "cloudAmplitude", "cloudExtinctionScale", "clipmapResolution", "clipmapLevels", "clipmapUpdateBudgetMs",
            "fieldBandSigma", "latticeNodeSigma", "latticeSpacingInEll", "kernelRadiusInEll", "latticePairCapacity",
            "randomLatticePhase", "densityFirst", "sdfSunEnabled", "useRussianRoulette", "russianRouletteStartBounce")
    props = gp.properties
    config = {k: props[k] for k in keys}
    step = config["latticeSpacingInEll"] * min(config["correlationLength"], config["cloudCorrelationLength"])
    result = dict(case=args.case, width=width, height=height, step=step, seed=SEED, settings=config,
                  startupSeconds=time.perf_counter() - start, stages={})
    print("SETTINGS", result, flush=True)

    if args.warmup_full:
        gp.set_properties(dict(seed=SEED + 200000, sdfPrimaryNormals=False))
        for _ in range(args.warmup_full):
            app.frame()
    result["warmupFull"] = args.warmup_full

    if args.compare_nodes:
        # Keep both the static sign tree and the same frame seeds.
        # Only toggle the optional jumps, reversing the order to limit clock drift.
        modes = (("tree", 0.), ("adaptive", args.node_sigma))
        for r in range(args.rounds):
            for tag, margin in (modes if r % 2 == 0 else modes[::-1]):
                gp.set_properties(dict(seed=SEED + 1000 * r, sdfPrimaryNormals=False, latticeNodeSigma=margin))
                if not np.isclose(gp.properties["latticeNodeSigma"], margin):
                    raise RuntimeError("Unexpected node margin")
                row = result["stages"].setdefault(tag, dict(ms=[], roundMedians=[]))
                times = capture_ms(app, args.frames)
                row["ms"].extend(times)
                row["roundMedians"].append(float(np.median(times)))
                row["median"] = float(np.median(row["ms"]))
                print("PAIRED", tag, r, row["median"], flush=True)
        (folder / "node-comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        return

    def save():
        (folder / "profile.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")

    # Time the production pass with no statistics UAVs. Reverse the order for alternate rounds.
    stages = ("primary", "full")
    for r in range(args.rounds):
        for stage in (stages if r % 2 == 0 else stages[::-1]):
            gp.set_properties(dict(seed=SEED + 1000 * r, sdfPrimaryNormals=stage == "primary"))
            data = result["stages"].setdefault(stage, dict(ms=[], roundMedians=[]))
            times = capture_ms(app, args.frames)
            data["ms"].extend(times)
            data["roundMedians"].append(float(np.median(times)))
            data["p10"], data["median"], data["p90"] = np.percentile(data["ms"], [10, 50, 90]).tolist()
            data["passFPS"] = 1000. / data["median"]
            save()
            print("GPU", stage, r, data["median"], flush=True)
    if not args.stats:
        return

    # Keep readback and the instrumented shader separate from GPU timers.
    graph.mark_output("GPIS.traversalStats")
    graph.mark_output("GPIS.nodeStats")
    for stage in stages:
        primary = stage == "primary"
        gp.set_properties(dict(seed=SEED, sdfPrimaryNormals=primary))
        totals = np.zeros(8, dtype=np.float64)
        rgb = np.zeros((height, width, 3), dtype=np.float64)
        hits = 0
        for _ in range(args.stats):
            app.frame()
            pixels = output("color")
            if not np.isfinite(pixels).all():
                raise RuntimeError("Nonfinite GPIS output")
            rgb += pixels[:, :, :3]
            if primary:
                hits += int(np.count_nonzero(pixels[:, :, 3] >= 0.))
            totals += np.concatenate([output(name).mean(axis=(0, 1), dtype=np.float64)
                                      for name in ("traversalStats", "nodeStats")])
        data = result["stages"][stage]
        data["statsFrames"] = args.stats
        data["work"] = dict(zip(COUNTERS, (totals / args.stats).tolist()))
        if primary:
            data["hitRate"] = hits / (width * height * args.stats)
            if not 0 < data["hitRate"] < 1:
                raise RuntimeError("Unexpected primary coverage for the Sunrise view")
        else:
            rgb /= args.stats
            data["meanY"] = float(rgb.mean(axis=(0, 1)) @ [.2126, .7152, .0722])
            if data["meanY"] <= 0:
                raise RuntimeError("Empty shaded image")
            np.save(folder / "linear.npy", rgb.astype(np.float32))
        print("WORK", stage, data["work"], flush=True)
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("mountain", "cloud", "both"))
    parser.add_argument("--cloud-length", type=float, default=.052)
    parser.add_argument("--node-sigma", type=float, default=6.)
    parser.add_argument("--compare-nodes", action="store_true", help="Time full lighting with and without node jumps")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--warmup-full", type=int, default=0, help="Extra full-lighting frames before profiling")
    parser.add_argument("--frames", type=int, default=12, help="Timed frames per stage and round")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--stats", type=int, default=6, help="Untimed frames per stage, zero disables readback")
    parser.add_argument("--output", type=Path, default=ASSETS / "speed")
    args = parser.parse_args()
    if args.compare_nodes and (args.node_sigma <= 0 or args.rounds < 2):
        parser.error("Paired timing requires a positive node margin and at least two rounds.")
    if args.width < 16 or args.width % 16 or min(args.frames, args.rounds) < 1 or min(args.stats, args.warmup_full) < 0:
        parser.error("Use a positive width divisible by 16, positive timing counts and a nonnegative stats count.")
    run(args)
