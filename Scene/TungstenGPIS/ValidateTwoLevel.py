"""Compare single-level, Tungsten two-level and gradient-matched GPIS rendering.

Quick D3D12 test of all four scenes:
    python -B Scene/TungstenGPIS/ValidateTwoLevel.py --width 64 --samples 3 --frames 3 --check-octree
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from ValidateOctree import ROOT, SCENES, SEED, capture, compare, configure, create_pass


MODES = ("single", "tungsten", "gradient_matched")
OUT = ROOT / "build/TungstenGPIS/two-level"


def select_mode(gp, mode):
    gp.set_properties({"latticeMode": mode, "seed": SEED})
    if gp.properties.get("latticeMode") != mode:
        raise RuntimeError(f"Failed to select latticeMode {mode}")


def statistics(values, reference):
    # Different lattices can change individual paths. Compare pixel means and
    # estimate the sampling error in their paired, image-wide difference.
    delta = np.subtract(values, reference, dtype=np.float64)
    frame_delta = delta.reshape(len(values), -1).mean(axis=1)
    return {
        "mean": float(values.mean(dtype=np.float64)),
        "delta_vs_single": float(frame_delta.mean()),
        "delta_se": float(frame_delta.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None,
        "rmse_of_pixel_means": float(np.sqrt(np.square(delta.mean(axis=0)).mean())),
    }


def summarize(images, reference, primary):
    rgb = images[..., :3]
    if primary:
        distance = images[..., 3]
        hits = distance >= 0
        if not hits.any():
            raise RuntimeError("No primary GPIS hits")
        return {
            "coverage": statistics(hits, reference[..., 3] >= 0),
            "mean_hit_distance": float(distance[hits].mean(dtype=np.float64)),
            "mean_hit_albedo": rgb[hits].mean(axis=0, dtype=np.float64).tolist(),
        }
    weights = np.array([.2126, .7152, .0722])
    return {
        "mean_rgb": rgb.mean(axis=(0, 1, 2), dtype=np.float64).tolist(),
        "luminance": statistics(rgb @ weights, reference[..., :3] @ weights),
    }


def benchmark(app, gp, frames):
    configure(gp, primary=False, enabled=True)
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    times = {name: [] for name in MODES}
    for mode in (0, 1, 2, 2, 1, 0):
        select_mode(gp, mode)
        for _ in range(5):
            app.frame()
        # The first capture frame initializes the profiler's event lanes.
        profiler.start_capture(frames + 1)
        for _ in range(frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
        records = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
        if len(records) != frames or not np.isfinite(records).all() or min(records) <= 0:
            raise RuntimeError(f"Invalid GPIS GPU timestamps for {MODES[mode]}")
        times[MODES[mode]].extend(records)
    profiler.enabled = False
    return {name: float(np.median(records)) for name, records in times.items()}


def validate(name, args):
    import falcor as f

    folder = ROOT / "Scene" / name
    width = args.width
    height = max(1, round(width / SCENES[name][0]))
    app = f.Testbed(width=width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph(name)
    gp = create_pass(graph, folder, name)
    if gp.properties.get("latticeMode") != 0:
        raise RuntimeError("Expected the default single-level lattice")
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(folder / f"{name}.pyscene")
    app.scene.camera.aspectRatio = width / height
    app.frame()

    result = dict(scene=name, width=width, height=height, samples=args.samples, seed=SEED,
                  latticeBaseEll=gp.properties["latticeBaseEll"], latticePairCapacity=gp.properties["latticePairCapacity"],
                  latticeSpacingInEll=gp.properties["latticeSpacingInEll"], kernelRadiusInEll=gp.properties["kernelRadiusInEll"],
                  tabulatedOctreeSigma=gp.properties["tabulatedOctreeSigma"], restored_single={})
    for output in ("primary", "lit"):
        primary = output == "primary"
        ref = capture(app, graph, gp, primary, True, args.samples, height, width)
        result[output] = {MODES[0]: summarize(ref, ref, primary)}
        for mode in (1, 2):
            select_mode(gp, mode)
            images = capture(app, graph, gp, primary, True, args.samples, height, width)
            result[output][MODES[mode]] = summarize(images, ref, primary)
            if primary and args.check_octree:
                n = min(2, args.samples)
                off = capture(app, graph, gp, primary, False, n, height, width)
                result.setdefault("octree_primary", {})[MODES[mode]] = compare(off, images[:n], primary)
            del images
        select_mode(gp, 0)
        restored = capture(app, graph, gp, primary, True, args.samples, height, width)
        result["restored_single"][output] = bool(np.array_equal(restored, ref))
        del restored, ref
        print(name, output, result[output], flush=True)

    if args.frames:
        result["timed_frames_per_mode"] = 2 * args.frames
        result["lit_median_gpu_ms"] = benchmark(app, gp, args.frames)
        print(name, "lit GPU ms", result["lit_median_gpu_ms"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    if not all(result["restored_single"].values()):
        raise RuntimeError(f"Single-level frames changed after switching modes. See {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, action="append", help="Repeat to select a subset. Default is all four.")
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--samples", type=int, default=6, help="Frames for each primary and lit comparison.")
    parser.add_argument("--frames", type=int, default=5, help="Timed lit frames per round. Use 0 to skip timing.")
    parser.add_argument("--check-octree", action="store_true", help="Compare up to two primary frames with skipping disabled.")
    args = parser.parse_args()
    if min(args.width, args.samples) < 1 or args.frames < 0:
        parser.error("Choose positive width and samples and a non-negative frame count.")
    scenes = args.scene or list(SCENES)
    if len(scenes) == 1:
        validate(scenes[0], args)
    else:
        # Release the large D3D12 textures between scenes.
        for name in scenes:
            cmd = [sys.executable, "-B", __file__, "--scene", name, "--width", str(args.width),
                   "--samples", str(args.samples), "--frames", str(args.frames)]
            subprocess.run(cmd + (["--check-octree"] if args.check_octree else []), check=True)
