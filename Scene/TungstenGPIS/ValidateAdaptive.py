"""Paired Lattice GPIS leaf-size and adaptive intersection tests on D3D12.

Run from the repository root with the Release python module on PYTHONPATH.
The reference for adaptive tests always uses the same single-cell octree.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ValidateOctree import ROOT, SCENES, SEED, create_pass


MODES = {"fine": (1, 0), "brick": (4, 0), "two": (1, 2), "four": (1, 4), "uncut": (0, 0),
         "nodes": (1, 0), "nodes4": (1, 4)}
COUNTERS = ("visited_cells", "convolutions", "accepted_two", "accepted_four")
NODE_COUNTERS = ("node_tests", "node_jumps", "crossed_planes", "conditioned_jumps")


def timed_frames(app, frames):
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
    times = next(event["records"] for key, event in events.items() if key.endswith("/GPIS/gpu_time"))
    if len(times) != frames or not np.isfinite(times).all() or min(times) <= 0:
        raise RuntimeError(f"Invalid GPIS GPU timings {times}")
    return list(map(float, times))


def compare(ref, test, primary):
    diff = np.abs(test-ref)
    stats = dict(samples=int(ref[..., 0].size), changed=int(np.any(diff != 0, axis=-1).sum()))
    if primary:
        a, b = ref[..., 3], test[..., 3]
        hit_a, hit_b = a >= 0, b >= 0
        both = hit_a & hit_b
        if not both.any():
            raise RuntimeError("No common hits with the reference")
        stats.update(hits=int(hit_b.sum()), lost=int((hit_a & ~hit_b).sum()), added=int((hit_b & ~hit_a).sum()),
                     depth_mae=float(diff[..., 3][both].mean(dtype=np.float64)), depth_max=float(diff[..., 3][both].max()),
                     changed_depths=int(((a != b) & both).sum()),
                     normal_mae=float(diff[..., :3][both].mean(dtype=np.float64)),
                     normal_max=float(diff[..., :3][both].max()))
    else:
        luminance = test[..., :3] @ np.array([.2126, .7152, .0722])
        stats.update(rgb_mae=float(diff[..., :3].mean(dtype=np.float64)), rgb_max=float(diff[..., :3].max()),
                     mean_image_mae=float(np.abs((ref[..., :3]-test[..., :3]).mean(axis=0, dtype=np.float64)).mean()),
                     mean_luminance=float(luminance.mean()))
    return stats


def run(args):
    import falcor as f

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    w, h = args.width, round(args.width / SCENES[args.scene][0])
    folder = ROOT / "Scene" / args.scene
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    # Finish scene import before the large GPIS textures become resident.
    app.load_scene(folder / (args.scene + ".pyscene"))
    app.scene.camera.aspectRatio = w/h
    graph = app.create_render_graph(args.scene)
    gp = create_pass(graph, folder, args.scene)
    assert gp.properties["tabulatedOctreeLeafSize"] == 1 and gp.properties["latticeAdaptiveSteps"] == 0
    assert gp.properties["latticeNodeSigma"] == 0.
    use_nodes = any(m.startswith("nodes") for m in args.modes)
    graph.mark_output("GPIS.color")
    if args.counts:
        graph.mark_output("GPIS.traversalStats")
        if use_nodes:
            graph.mark_output("GPIS.nodeStats")
    app.render_graph = graph
    app.frame()
    modes = list(dict.fromkeys(["fine"] + args.modes))
    report = dict(scene=args.scene, width=w, height=h, samples=args.samples, seed=SEED, band=args.band,
                  spacing=gp.properties["latticeSpacingInEll"], frames=args.frames, rounds=args.rounds)
    if use_nodes:
        report["node_sigma"] = args.node_sigma
    for stage in args.stages:
        primary = stage == "primary"
        result = report[stage] = {}

        def select(mode, seed):
            size, steps = MODES[mode]
            props = dict(seed=seed, sdfPrimaryNormals=primary, sdfGroundEnabled=not primary,
                         tabulatedOctree=bool(size), tabulatedOctreeLeafSize=size or 1,
                         tabulatedOctreeSigma=args.band, latticeAdaptiveSteps=steps,
                         latticeNodeSigma=args.node_sigma if mode.startswith("nodes") else 0.)
            gp.set_properties(props)
            for key, value in props.items():
                actual = gp.properties[key]
                if actual != (np.float32(value) if isinstance(value, float) else value):
                    raise RuntimeError(f"Unexpected value for {key}")

        ref = None
        for mode in modes:
            if args.counts and mode.startswith("nodes") and "node_setup_sync_ms" not in report:
                # The previous mode's readback already drained the queue.
                # Force completion of the new buffers before tracing. Includes
                # property changes, build shader setup and one color readback.
                start = perf_counter()
                select(mode, SEED)
                graph.get_output("GPIS.color").to_numpy()
                report["node_setup_sync_ms"] = (perf_counter() - start) * 1000.
            else:
                select(mode, SEED)
            images = np.empty((args.samples, h, w, 4), dtype=np.float32)
            if args.counts:
                work = np.zeros((h, w, 4), dtype=np.uint64)
                if use_nodes:
                    nodes = np.zeros_like(work)
            for image in images:
                app.frame()
                image[:] = graph.get_output("GPIS.color").to_numpy().reshape(h, w, 4)
                if args.counts:
                    work += graph.get_output("GPIS.traversalStats").to_numpy().reshape(h, w, 4)
                    if use_nodes:
                        nodes += graph.get_output("GPIS.nodeStats").to_numpy().reshape(h, w, 4)
            if not np.isfinite(images).all():
                raise RuntimeError(f"Non-finite {mode} output")
            if ref is None:
                ref = images
            stats = result[mode] = compare(ref, images, primary)
            if args.counts:
                totals = work.sum(axis=(0, 1))
                if not totals[0] or not totals[1] or (MODES[mode][1] < 4 and totals[3]) or (not MODES[mode][1] and totals[2]):
                    raise RuntimeError(f"Invalid traversal counters for {mode}: {totals}")
                stats["counts"] = dict(zip(COUNTERS, map(int, totals)))
                stats["per_sample"] = dict(zip(COUNTERS, (totals / stats["samples"]).tolist()))
                if use_nodes:
                    totals = nodes.sum(axis=(0, 1))
                    if (not mode.startswith("nodes") and totals.any()) or totals[1] > totals[0] or totals[3] > totals[1]:
                        raise RuntimeError(f"Invalid node counters for {mode}: {totals}")
                    stats["counts"].update(zip(NODE_COUNTERS, map(int, totals)))
                    stats["per_sample"].update(zip(NODE_COUNTERS, (totals / stats["samples"]).tolist()))
                    if args.save_mean:
                        np.save(out / f"{args.scene}-{stage}-{mode}-nodes.npy", nodes.astype(np.float32) / args.samples)
                if args.save_mean:
                    np.save(out / f"{args.scene}-{stage}-{mode}-counts.npy", work.astype(np.float32) / args.samples)
            elif args.save_mean:
                np.save(out / f"{args.scene}-{stage}-{mode}.npy", images.mean(0))
            print(stage, mode, stats, flush=True)
            stats["gpu_ms"] = []
            del images
        # Changing properties resets the seed before each paired frame block.
        # Interleave all modes, reversing the order every other round.
        for i in range(args.rounds):
            for mode in (modes if i % 2 == 0 else modes[::-1]):
                select(mode, SEED+5000*(i+1))
                result[mode]["gpu_ms"].append(timed_frames(app, args.frames))
        if args.rounds:
            base = np.median(result["fine"]["gpu_ms"], axis=1)
            for mode, stats in result.items():
                times = stats["gpu_ms"]
                stats["median_ms"] = float(np.median(times))
                stats["paired_speedup_vs_fine"] = float(np.median(base / np.median(times, axis=1)))
                print(stage, mode, "ms", stats["median_ms"], "vs fine", stats["paired_speedup_vs_fine"], flush=True)
        suffix = "-counts" if args.counts else ""
        (out / f"{args.scene}{suffix}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="CoffeeMug")
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--band", type=float, default=3.)
    parser.add_argument("--node-sigma", type=float, default=6., help="Margin used with --modes nodes or nodes4.")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=4, help="Use 0 for paired images only.")
    parser.add_argument("--stages", nargs="+", choices=("primary", "lit"), default=["primary", "lit"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["brick", "two", "four"])
    parser.add_argument("--save-mean", action="store_true", help="Save mean RGBA, or per-pixel mean traversal counts with --counts.")
    parser.add_argument("--counts", action="store_true", help="Collect traversal counts in place of GPU timings.")
    parser.add_argument("--output", type=Path, default=ROOT / "build/TungstenGPIS/adaptive")
    args = parser.parse_args()
    if not np.isfinite(args.node_sigma) or args.node_sigma <= 0:
        parser.error("Use a finite positive margin for the node comparison.")
    if args.width < 2 or min(args.samples, args.frames, args.band) <= 0 or args.rounds < 0:
        parser.error("Choose positive sizes and a nonnegative round count.")
    if args.counts:
        args.rounds = 0
    run(args)
