"""Time a single Dragon mirror estimator, including generation, tracing and accumulation.

    python -B Scene/CorrelatedLayers/ValidateMirrorTime.py fcc --seconds 10

Use a separate invocation for each method to release its GPU resources.
The first 64 timed samples can be checked against ValidateGlobalMirror.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from Fields import ROOT, falcor
from Render import display, png
from ValidateLatticeLighting import Y


BASE = ROOT / "build/FCC/MirrorGradient"
METHODS = ("fcc", "recache", "bsdf", "mis")
WARMUP = 8


def setup(args):
    folder = ROOT / "Scene/DragonGPIS"
    f = falcor()
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / "DragonGPIS.pyscene")
    app.scene.camera.aspectRatio = args.width / args.height
    graph = app.create_render_graph("MirrorTime")
    # Start earlier so the first timed sample uses exactly the requested seed.
    settings = dict(sdfFile=str(folder / "DragonGPIS.gpis"), shaderballReference=True,
                    shaderballSize=args.size, shaderballEnvScale=0., seed=args.seed - WARMUP,
                    sdfSunEnabled=False, sdfSkyLighting=False, sdfUseSceneEnvMap=False, sdfGroundEnabled=False,
                    useNEE=args.method == "mis", useMIS=args.method == "mis")
    if args.method in ("bsdf", "mis"):
        plugin = "LatticeGPISPass"
        settings.update(sdfBSDF="ggx", useMirrorNEE=True, latticeMode=0, latticePairCapacity=64,
                        latticeSpacingInEll=.5, kernelRadiusInEll=3., tabulatedOctree=True, tabulatedOctreeSigma=3.,
                        useRussianRoulette=True, russianRouletteStartBounce=3)
    else:
        plugin = "ReCacheGPISPass"
        settings.update(sdfBSDF="conductor", maxScatters=20, freezeRealization=False, kappa=2., band=3.,
                        fccMode="cached" if args.method == "fcc" else "off")
        if args.method == "fcc":
            settings.update(fccSparse=True, fccTileSize=8)
    graph.create_pass("GPIS", plugin, settings)
    graph.create_pass("Accumulate", "AccumulatePass", dict(precisionMode="SingleCompensated", autoReset=False,
                                                          maxFrameCount=0))
    graph.add_edge("GPIS.color", "Accumulate.input")
    graph.mark_output("Accumulate.output")
    app.render_graph = graph
    return app, graph, settings


def measure(args):
    app, graph, settings = setup(args)
    def read():
        return graph.get_output("Accumulate.output").to_numpy().reshape(args.height, args.width, 4)[..., :3].copy()

    for _ in range(WARMUP):
        app.frame()
    app.device.wait()
    initial = read().astype(np.float64) * WARMUP
    checkpoints = []
    n = 0
    rate = None
    period = min(5., args.seconds / 20.)
    next_checkpoint = period
    print(f"START {args.method}  {args.seconds:g} seconds", flush=True)
    start = time.perf_counter()
    while True:
        before = time.perf_counter()
        left = args.seconds - (before - start)
        if left <= 0 or (rate and left * rate < .85):
            break
        if rate is None:
            count = 1
        else:
            count = max(1, int(rate * min(period, .55 * left)))
            if n < 64:
                count = min(count, 64 - n)
        for _ in range(count):
            app.frame()
        app.device.wait()
        end = time.perf_counter()
        elapsed = end - start
        if elapsed > args.seconds and checkpoints:
            break  # Never include a batch that finished outside the budget.
        n += count
        rate = count / (end - before)
        checkpoints.append((n, elapsed, read()))
        if elapsed >= next_checkpoint or n == 64:
            print(f"{args.method} {elapsed:.3f}s  {n} spp  {n / elapsed:.2f} spp/s", flush=True)
            next_checkpoint = elapsed + period * .95
    if len(checkpoints) < 3:
        raise RuntimeError("Insufficient samples for batch statistics. Increase the time budget.")

    # The GPU stores compensated prefix means. Differencing the prefix sums
    # excludes all warmup samples and preserves the uninterrupted seed stream.
    total, elapsed, prefix = checkpoints[-1]
    mean = (prefix.astype(np.float64) * (WARMUP + total) - initial) / total
    assert np.isfinite(mean).all() and mean.mean() > 0
    luminance = mean @ Y
    last, previous = 0, initial @ Y
    scatter = np.zeros_like(luminance)
    blocks = []
    check = None
    for n, t, img in checkpoints:
        if n == 64 and args.width == 512 and args.seed == 4031301 and args.size == 1.:
            ref = BASE / "global64" / (args.method + ".npz")
            if ref.exists():
                rgb = (img.astype(np.float64) * (WARMUP + n) - initial) / n
                diff = abs(rgb - np.load(ref)["rgb"])
                check = dict(mae=float(diff.mean()), max_abs=float(diff.max()))
        # Merge tiny end batches to keep the variance estimate well conditioned.
        if n != total and (n - last < .4 * period * total / elapsed or total - n < .4 * period * total / elapsed):
            continue
        current = (img @ Y) * (WARMUP + n)
        batch = (current - previous) / (n - last)
        scatter += (n - last) * (batch - luminance)**2
        blocks.append(dict(end_s=t, spp=n-last, mean_y=float(batch.mean())))
        last, previous = n, current
    if len(blocks) < 2:
        raise RuntimeError("Insufficient independent batches")
    var = scatter / ((len(blocks) - 1) * total)
    mean_y = float(luminance.mean())
    se = np.sqrt(sum(b["spp"] * (b["mean_y"] - mean_y)**2 for b in blocks) / ((len(blocks) - 1)*total))
    report = dict(method=args.method, gpu=app.device.info.adapter_name, width=args.width, height=args.height,
                  seed=args.seed, settings=settings, budget_s=args.seconds, elapsed_s=elapsed, spp=total,
                  spp_per_s=total/elapsed, ms_per_spp=elapsed*1000./total, mean_y=mean_y, se_y=float(se),
                  variance_mean_y=float(var.mean()), rms_noise_y=float(np.sqrt(var.mean())),
                  first64_check=check, warmup=WARMUP, blocks=blocks)
    path = args.out / args.method
    np.savez_compressed(path.with_suffix(".npz"), rgb=mean, variance_mean_y=var)
    png(display(np.maximum(mean, 0.)), path.with_suffix(".png"))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("DONE", {k:v for k,v in report.items() if k not in ("settings","blocks")}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", choices=METHODS)
    p.add_argument("--seconds", type=float, default=10.)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--seed", type=int, default=4031301)
    p.add_argument("--size", type=float, default=1.)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.width < 2 or not 0 < a.seconds < np.inf or not 0 < a.size < np.inf or not WARMUP <= a.seed < 2**32:
        p.error("Invalid resolution, time budget, light size or seed.")
    a.height = round(a.width / 2)
    if a.out is None:
        a.out = BASE / f"time{a.seconds:g}"
    a.out.mkdir(parents=True, exist_ok=True)
    measure(a)
