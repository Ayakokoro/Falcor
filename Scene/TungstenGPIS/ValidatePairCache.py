"""Check linear GPIS output and shader time across lattice pair cache capacities."""
import argparse
import json

import numpy as np

from ValidateOctree import create_pass, SCENES, ROOT, SEED


CAPACITIES = (16, 32, 64)


def select_capacity(gp, capacity):
    gp.set_properties({"latticePairCapacity": capacity, "seed": SEED})
    if gp.properties.get("latticePairCapacity") != capacity:
        raise RuntimeError(f"Failed to select {capacity} lattice pairs")


def benchmark(app, gp, frames):
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    times = {n: [] for n in CAPACITIES}
    for n in CAPACITIES + CAPACITIES[::-1]:
        select_capacity(gp, n)
        for _ in range(5):
            app.frame()
        # The first capture frame initializes the event lanes.
        profiler.start_capture(frames + 1)
        for _ in range(frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
        records = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
        if len(records) != frames or not np.isfinite(records).all() or min(records) <= 0:
            raise RuntimeError(f"Invalid GPU timestamps for {n} pairs")
        times[n].extend(records)
    profiler.enabled = False
    return {n: float(np.median(values)) for n, values in times.items()}


def validate(name, width, samples, frames):
    import falcor as f

    folder = ROOT / "Scene" / name
    height = max(1, round(width / SCENES[name][0]))
    app = f.Testbed(width=width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph(name)
    gp = create_pass(graph, folder, name)
    scene_capacity = gp.properties["latticePairCapacity"]
    gp.set_properties({"sdfPrimaryAlbedo": False, "sdfPrimaryDistance": False, "sdfGroundEnabled": True})
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(folder / f"{name}.pyscene")
    app.scene.camera.aspectRatio = width / height
    app.frame()

    def capture(n):
        select_capacity(gp, n)
        images = np.empty((samples, height, width, 4), dtype=np.float32)
        for image in images:
            app.frame()
            image[:] = graph.get_output("GPIS.color").to_numpy().reshape(height, width, 4)
        if not np.isfinite(images).all():
            raise RuntimeError(f"Non-finite output for {n} pairs")
        return images

    ref = capture(16)
    comparisons = {}
    for n in (32, 64, 16):
        diff = np.abs(capture(n) - ref)
        comparisons[str(n) if n != 16 else "restored_16"] = {
            "changed_pixels_per_frame": np.any(diff != 0, axis=-1).sum(axis=(1, 2)).tolist(),
            "max_abs": float(diff.max()), "mae": float(diff.mean(dtype=np.float64))}
    try:
        gp.set_properties({"latticePairCapacity": 48})
    except (f.RuntimeError, RuntimeError) as error:
        if "latticePairCapacity" not in str(error):
            raise
        if gp.properties["latticePairCapacity"] != 16:
            raise RuntimeError("Rejected capacity changed the active configuration")
    else:
        raise RuntimeError("Invalid lattice pair capacity 48 was accepted")

    result = dict(scene=name, width=width, height=height, seed=SEED, samples=samples, reference=16, scene_capacity=scene_capacity,
                  rgba=comparisons, rejected_48=True, frames_per_capacity=2 * frames,
                  median_gpu_ms=benchmark(app, gp, frames))
    out = ROOT / "build/TungstenGPIS/pair-cache"
    out.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / f"{name}.json").write_text(report, encoding="utf-8")
    print(report)
    if any(metrics["max_abs"] != 0 for metrics in comparisons.values()):
        raise RuntimeError(f"Cache capacity changed the reference frames. See {out / (name + '.json')}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, default="ChessSet")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--frames", type=int, default=12, help="Timed frames per capacity per round.")
    args = parser.parse_args()
    if min(args.width, args.samples, args.frames) < 1:
        parser.error("Width, samples and frames must be positive.")
    validate(args.scene, args.width, args.samples, args.frames)
