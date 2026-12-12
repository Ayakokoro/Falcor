"""Render Dragon without denoising, then compare to the original Lattice renderer."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from MacrofacetReport import DEFAULT, LEVELS, report
from ValidateOctree import ROOT, SCENES, SEED, create_pass


NAME = "DragonGPIS"
BASELINE = ROOT / "build/TungstenGPIS/statistical-denoise" / NAME
REFERENCE_SEED = SEED + 1_000_000


def graph_for(app, phase):
    import falcor as f

    graph = app.create_render_graph("DragonComparison")
    folder = ROOT / "Scene" / NAME
    if phase == "lattice":
        gp = create_pass(graph, folder, NAME, lattice_mode=2)
        gp.set_properties({"sdfGroundEnabled": True})
        mask = "hitInfo"
    else:
        _, sun, irradiance, ground, extent = SCENES[NAME]
        gp = graph.create_pass("GPIS", "MacrofacetGPISPass", {
            "sdfFile": str(folder / (NAME+".gpis")), "phase": phase, "seed": SEED,
            "sdfSunEnabled": True, "sdfSunDirection": f.float3(*sun), "sdfSunIrradiance": f.float3(*irradiance),
            "sdfUseSceneEnvMap": True, "sdfSunSkyScale": 1., "sdfGroundEnabled": True,
            "sdfGroundHalfExtent": extent, "sdfGroundAlbedo": f.float3(*ground),
            "tabulatedOctree": True, "tabulatedOctreeSigma": 3.,
            "useRussianRoulette": True, "russianRouletteStartBounce": 3, "maxBounces": 20,
        })
        if gp.properties["phase"] != phase:
            raise ValueError("Unexpected macrofacet phase")
        mask = "coverage"
    for p, channel in (("Color", "color"), ("Mask", mask)):
        graph.create_pass(p, "AccumulatePass", {"precisionMode": "Single"})
        graph.add_edge("GPIS." + channel, p + ".input")
        graph.mark_output(p + ".output")
    app.render_graph = graph
    app.load_scene(folder / (NAME+".pyscene"))
    app.scene.camera.aspectRatio = 2.
    app.frame()
    return graph, gp


def measure(app, gp, frames):
    gp.set_properties({"seed": SEED})
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    for _ in range(5):
        app.frame()
    profiler.start_capture(frames+1)
    for _ in range(frames+1):
        app.frame()
    events = profiler.end_capture()["events"]
    profiler.enabled = False
    records = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
    if len(records) != frames or not np.isfinite(records).all() or min(records) <= 0:
        raise RuntimeError(f"Invalid GPU timing {records}")
    return float(np.median(records))


def capture(args, phase, out):
    import falcor as f

    w, h = args.width, args.width//2
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph, gp = graph_for(app, phase)

    def read(key):
        a = graph.get_output(key + ".output").to_numpy().reshape(h, w, 4)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite {phase} {key}")
        return a[..., :3].copy() if key == "Color" else a[..., 0].copy()

    ms = measure(app, gp, args.frames)
    print(f"{phase} GPU median {ms:.3f} ms", flush=True)
    gp.set_properties({"seed": SEED})
    data = {}
    for n in range(1, max(LEVELS)+1):
        app.frame()
        if n in LEVELS:
            data[f"spp{n}"] = read("Color")
            if n == 1:
                mask = read("Mask")
                if not np.all((mask == 0.) | (mask == 1.)) or not 0.1 < mask.mean() < .5:
                    raise ValueError(f"Unexpected {phase} primary mask")
    if phase == "lattice":
        # Reuse the previous high-spp capture only after validating the current
        # renderer's options and the actual low-spp images, pixel for pixel.
        for n in LEVELS:
            np.savez(out / f"{n}.npz", A=data[f"spp{n}"])
        if not args.fresh and (BASELINE/"reference.json").is_file():
            ref = json.loads((BASELINE/"reference.json").read_text(encoding="utf-8"))
            same = (ref["width"],ref["height"],ref["samples"],ref["seed"]) == (w,h,args.samples,REFERENCE_SEED)
            same &= all(gp.properties[k] == v for k,v in ref["settings"].items())
            if same and all((BASELINE/f"{n}.npz").is_file() for n in LEVELS):
                for n in LEVELS:
                    with np.load(BASELINE/f"{n}.npz") as prev:
                        same &= np.array_equal(prev["A"],data[f"spp{n}"])
                if same and (BASELINE/"reference.npz").is_file():
                    with np.load(BASELINE/"reference.npz") as saved:
                        data["reference"] = saved["reference"]
                    print("Matched cached Lattice reference at all three checkpoints", flush=True)
    else:
        gp.set_properties({"seed": SEED, "sdfDirectOnly": True})
        app.frame()
        direct = read("Color")
        np.testing.assert_array_equal(read("Mask"), mask)
        if not direct.max() > 0 or np.array_equal(direct,data["spp1"]):
            raise ValueError("Expected nonzero direct light and indirect transport")
        gp.set_properties({"seed": SEED, "sdfDirectOnly": False, "sdfPrimaryAlbedo": True})
        app.frame()
        np.testing.assert_array_equal(read("Mask"), mask)
        np.testing.assert_array_equal(read("Color").max(axis=2) > 0., mask > 0.)
        gp.set_properties({"seed": SEED, "sdfPrimaryAlbedo": False})
        app.frame()
        np.testing.assert_array_equal(read("Color"), data["spp1"])
    cached = "reference" in data
    samples = min(args.samples,128) if cached else args.samples
    gp.set_properties({"seed": REFERENCE_SEED})
    start = time.perf_counter()
    for n in range(1, samples+1):
        app.frame()
        if n == samples or n % 256 == 0:
            current = read("Color")
            print(phase, n, "spp", round(time.perf_counter()-start,2), "s", current.mean(axis=(0,1)), flush=True)
    if not cached:
        data["reference"] = current
    data["coverage"] = read("Mask")
    if not 0.1 < data["coverage"].mean() < .5 or data["reference"].max() <= 0:
        raise ValueError("Empty or invalid reference")
    key = "lattice" if phase == "lattice" else "volume"
    np.savez(out/(key+".npz"), **data)
    return {key+"_ms":ms, key+"_coverage_samples":samples, key+"_cached":cached}


def compare_budgets(root):
    """Replay only the missing Lattice prefixes at each volume time budget."""
    import falcor as f

    folders = [root, root/"ggx"]
    plans = {}
    for folder in folders:
        meta = json.loads((folder/"meta.json").read_text(encoding="utf-8"))
        w, h = meta["width"], meta["height"]
        counts = [int(n * meta["volume_ms"] / meta["lattice_ms"]) for n in LEVELS]
        if max(counts) >= meta["reference_seed"] - meta["low_seed"]:
            raise ValueError("Lattice time budget overlaps the reference stream")
        plans[folder] = (meta, counts)
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph, gp = graph_for(app, "lattice")
    gp.set_properties({"seed": SEED})
    needed = set(LEVELS).union(*(counts for _, counts in plans.values()))
    images = {}
    for n in range(1, max(needed)+1):
        app.frame()
        if n in needed:
            images[n] = graph.get_output("Color.output").to_numpy().reshape(h,w,4)[..., :3].copy()
            if n in LEVELS:
                with np.load(root/f"{n}.npz") as prev:
                    np.testing.assert_array_equal(images[n],prev["A"])
    for folder, (meta, counts) in plans.items():
        np.savez(folder/"budget.npz", **{f"spp{n}":images[n] for n in counts if n > 0 and n not in LEVELS})
        meta["budget_spp"] = counts
        (folder/"meta.json").write_text(json.dumps(meta,indent=2,allow_nan=False), encoding="utf-8")
        report(folder)


def main(args):
    if args.budget_only:
        compare_budgets(args.root)
        return
    args.root.mkdir(parents=True, exist_ok=True)
    meta = dict(width=args.width, height=args.width//2, samples=args.samples, timing_frames=args.frames,
                low_seed=SEED, reference_seed=REFERENCE_SEED, octree_sigma=3., lattice_mode=2,
                lattice_spacing_in_ell=.5, max_bounces=20, rr_start=3)
    meta.update(capture(args, "lattice", args.root))
    for phase in ("conductor","ggx"):
        out = args.root if phase == "conductor" else args.root/"ggx"
        if out != args.root:
            out.mkdir(exist_ok=True)
            for name in ("lattice", *LEVELS):
                with np.load(args.root/f"{name}.npz") as source:
                    np.savez(out/f"{name}.npz", **source)
        details = dict(meta, phase=phase, **capture(args,phase,out))
        (out/"meta.json").write_text(json.dumps(details,indent=2,allow_nan=False), encoding="utf-8")
    compare_budgets(args.root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--fresh", action="store_true", help="Ignore the validated Lattice reference cache.")
    parser.add_argument("--budget-only", action="store_true", help="Refresh just the equal-time Lattice prefixes and reports.")
    parser.add_argument("--root", type=Path, default=DEFAULT)
    opts = parser.parse_args()
    if opts.width < 32 or opts.width%2 or opts.samples <= max(LEVELS) or opts.frames < 2:
        parser.error("Expected even width >= 32, samples > 16 and frames >= 2")
    main(opts)
