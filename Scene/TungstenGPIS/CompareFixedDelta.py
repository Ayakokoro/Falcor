"""Measure the fixed 4^3 pointwise Delta and single-lattice GPIS passes on real assets.

Run from the Falcor root with Release Python bindings. For scaled Dragon fields
run PrepareDragonScale.py once first. Each child owns just one copy of the grid.
"""
import argparse
import json
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np

from DenoiseReport import display, png
from ValidateOctree import ROOT, SCENES, SEED

OUT = ROOT / "build/TungstenGPIS/fixed-delta"
CASES = ("DragonGPIS", "Dragon-s16", "Dragon-s32", "Dragon-s64", "Statue", "ChessSet")
METHODS = ("fixed", "lattice")


def field(case):
    if case.startswith("Dragon-s"):
        return "DragonGPIS", OUT / "fields" / (case + ".gpis")
    return case, ROOT / "Scene" / case / (case + ".gpis")


def timings(app, frames):
    p = app.profiler
    p.enabled, p.paused = True, False
    for _ in range(5):
        app.frame()
    p.start_capture(frames + 1)
    for _ in range(frames + 1):
        app.frame()
    events = p.end_capture()["events"]
    p.enabled = False
    times = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
    if len(times) != frames or not np.isfinite(times).all() or min(times) <= 0:
        raise ValueError(f"Invalid profile {times}")
    return list(map(float, times))


def run(args, case):
    import falcor as f
    name, asset = field(case)
    method = args.method
    folder = ROOT / "Scene" / name
    aspect, sun, rgb, ground, extent = SCENES[name]
    w, h = args.width, round(args.width / aspect)
    target = args.output / case
    target.mkdir(parents=True, exist_ok=True)
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / (name + ".pyscene"))
    app.scene.camera.aspectRatio = w / h
    graph = app.create_render_graph("FixedComparison")
    options = dict(tabulatedOctree=True, tabulatedOctreeSigma=3., tabulatedOctreeLeafSize=1,
                   useRussianRoulette=True, russianRouletteStartBounce=3, sdfUseSceneEnvMap=True,
                   sdfSunSkyScale=1.)
    if method == "fixed":
        plugin = "MacrofacetGPISPass"
        options.update(tracking="fixed", phase="ggx", maxBounces=20)
    else:
        plugin = "LatticeGPISPass"
        scene = run_path(str(folder / "RenderGPIS.py"))
        options.update(sdfBSDF="ggx", sdfSkyLighting=True, latticeMode=0, latticeKnotSubdivisions=0,
                       latticePairCapacity=scene["PAIR_CAPACITY"], latticeSpacingInEll=.5,
                       kernelRadiusInEll=3., latticeNodeSigma=6., latticeAdaptiveSteps=0)
    extra = {} if method == "fixed" else {"latticeBaseEll": scene["LATTICE_BASE_ELL"]}
    gp = graph.create_pass("GPIS", plugin, dict(
        sdfFile=str(asset.resolve(strict=True)), seed=SEED, sdfSunEnabled=True, sdfGroundEnabled=True,
        sdfSunDirection=f.float3(*sun), sdfSunIrradiance=f.float3(*rgb), sdfGroundHalfExtent=extent,
        sdfGroundAlbedo=f.float3(*ground), **options, **extra))
    props = gp.properties
    for k, v in options.items():
        if props[k] != v:
            raise ValueError((k, props[k], v))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    meta = dict(name=case, asset=str(asset), method=method, width=w, height=h, settings=options,
                seed=SEED, sun=sun, sunRGB=rgb, ground=ground, extent=extent, batches=args.batches)
    for stage in ("primary", "lit"):
        primary = stage == "primary"
        gp.set_properties(dict(seed=SEED, sdfPrimaryAlbedo=primary, sdfPrimaryDistance=primary,
                               sdfGroundEnabled=not primary, sdfSunEnabled=not primary))
        ms = timings(app, args.frames)
        n = args.primary_spp if primary else args.spp
        stats = meta[stage] = dict(ms=ms, p50=float(np.median(ms)), spp=n)
        print("TIME", case, method, stage, round(stats["p50"], 4), flush=True)
        gp.set_properties(dict(seed=SEED))
        channels = 2 if primary else 3
        batches = np.zeros((args.batches, h, w, channels), dtype=np.float32)
        per = n // args.batches
        for batch in batches:
            for _ in range(per):
                app.frame()
                v = graph.get_output("GPIS.color").to_numpy().reshape(h, w, 4)
                if not np.isfinite(v).all():
                    raise RuntimeError(f"{case} {method} {stage} produced nonfinite samples")
                if primary:
                    hit = v[..., 3] >= 0
                    batch[..., 0] += hit
                    batch[..., 1] += np.where(hit, v[..., 3], 0)
                else:
                    batch += v[..., :3]
            batch /= per
        avg = batches.mean(axis=0, dtype=np.float64)
        if np.array_equal(batches[0], batches[-1]) or avg.max() <= 0:
            raise RuntimeError("Empty or repeated samples")
        if primary:
            stats["coverage"] = float(avg[..., 0].mean())
            stats["meanHitDepth"] = float(avg[..., 1].sum() / avg[..., 0].sum())
            pixels = np.repeat(avg[..., :1], 3, axis=2)
        else:
            stats["meanY"] = float(avg.mean(axis=(0, 1)) @ [.2126, .7152, .0722])
            pixels = display(avg)
        np.save(target / f"{method}-{stage}.npy", batches)
        png(pixels, target / f"{method}-{stage}.png")
        (target / f"{method}.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
        print("SAVED", case, method, stage, n, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", choices=CASES, nargs="+", default=["DragonGPIS"])
    p.add_argument("--method", choices=METHODS, help="Use one backend in this process.")
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--primary-spp", type=int, default=32)
    p.add_argument("--batches", type=int, default=8)
    args = p.parse_args()
    if (args.batches < 2 or min(args.spp, args.primary_spp, args.width, args.frames) < 1 or
            args.spp % args.batches or args.primary_spp % args.batches):
        p.error("Use positive dimensions and frame count, at least two batches and whole samples per batch.")
    if args.method:
        if len(args.cases) != 1:
            p.error("Use a single case with --method.")
        run(args, args.cases[0])
        return
    for case in args.cases:
        for method in METHODS:
            subprocess.run([sys.executable, "-B", __file__, "--method", method, "--cases", case,
                            "--output", str(args.output), "--width", str(args.width), "--frames", str(args.frames),
                            "--spp", str(args.spp), "--primary-spp", str(args.primary_spp), "--batches", str(args.batches)],
                           check=True)
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("FixedDeltaReport.py")),
                    "--output", str(args.output), "--cases", *args.cases], check=True)


if __name__ == "__main__":
    main()
