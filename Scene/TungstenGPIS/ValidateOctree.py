"""Compare tabulated GPIS traversal with and without sparse octree skipping."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/TungstenGPIS/octree"
SEED = 20261024

# Aspect ratio, sun direction, irradiance, ground albedo and half extent from RenderGPIS.py.
SCENES = {
    "ChessSet": (2., (-.12, 1, .17), (1.57,) * 3, (.235, .179, .113), 6.),
    "CoffeeMug": (.75, (0, 1, .035), (3.68, 3.07, 2.3), (.69, .63, .55), 10.),
    "DragonGPIS": (2., (0, 1, 0), (4.51,) * 3, (.2,) * 3, 10.),
    "Statue": (2., (-.1, -.044, 1), (3.22, 1.23, 2.61), (.5,) * 3, 2.51),
}


def configure(gp, primary, enabled):
    # set_properties resets the pass's frame index. Leave sdfFile untouched to reuse the field.
    gp.set_properties({"seed": SEED, "tabulatedOctree": enabled, "sdfPrimaryAlbedo": primary,
                       "sdfPrimaryDistance": primary, "sdfGroundEnabled": not primary})
    if gp.properties.get("tabulatedOctree") != enabled:
        raise RuntimeError("Rebuild LatticeGPISPass with tabulatedOctree support.")


def capture(app, graph, gp, primary, enabled, samples, height, width):
    configure(gp, primary, enabled)
    images = np.empty((samples, height, width, 4), dtype=np.float32)
    for image in images:
        app.frame()
        image[:] = graph.get_output("GPIS.color").to_numpy().reshape(height, width, 4)
    if not np.isfinite(images).all():
        raise RuntimeError("Non-finite GPIS output")
    return images


def errors(a, b):
    diff = np.abs(a - b)
    if not diff.size:
        return {"mae": None, "max_abs": None}
    return {"mae": float(diff.mean(dtype=np.float64)), "max_abs": float(diff.max())}


def compare(off, on, primary):
    # Count discrepancies in individual samples before any temporal averaging.
    changed = np.any(off != on, axis=-1)
    result = {"changed_pixels_per_frame": changed.sum(axis=(1, 2)).tolist(),
              "changed_fraction": float(changed.mean())}
    if primary:
        a, b = off[..., 3], on[..., 3]
        hit_a, hit_b = a >= 0, b >= 0
        common = hit_a & hit_b
        if not hit_a.any():
            raise RuntimeError("The camera missed the reference field")
        result.update(hits_off=int(hit_a.sum()), hits_on=int(hit_b.sum()),
                      mask_mismatches=int((hit_a != hit_b).sum()),
                      reference_only_hits=int((hit_a & ~hit_b).sum()),
                      octree_only_hits=int((hit_b & ~hit_a).sum()),
                      changed_common_distances=int(((a != b) & common).sum()),
                      distance=errors(a[common], b[common]),
                      albedo=errors(off[..., :3][common], on[..., :3][common]))
    else:
        result["rgb"] = errors(off[..., :3], on[..., :3])
    return result


def benchmark(app, gp, primary, frames):
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    records = {False: [], True: []}
    # Reverse the second round to reduce ordering bias. No readback during timing.
    for enabled in (False, True, True, False):
        configure(gp, primary, enabled)
        for _ in range(5):
            app.frame()
        # The first capture frame sets up the profiler's event lanes.
        profiler.start_capture(frames + 1)
        for _ in range(frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
        times = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
        if len(times) != frames or not np.isfinite(times).all() or min(times) <= 0:
            raise RuntimeError(f"Invalid GPIS GPU timestamps {times}")
        records[enabled].extend(times)
    profiler.enabled = False
    off, on = (float(np.median(records[enabled])) for enabled in (False, True))
    return {"off_ms": off, "on_ms": on, "speedup": off / on, "frames_per_mode": len(records[False])}


def create_pass(graph, folder, name, lattice_mode=0):
    import falcor as f

    asset = (folder / f"{name}.gpis").resolve(strict=True)
    _, sun, rgb, ground, extent = SCENES[name]
    scene = run_path(str(folder / "RenderGPIS.py"))
    capacity = scene["PAIR_CAPACITY"]
    base_ell = scene["LATTICE_BASE_ELL"]
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "latticePairCapacity": capacity,
        "latticeMode": lattice_mode, "latticeBaseEll": base_ell,
        "latticeSpacingInEll": .5, "kernelRadiusInEll": 3.,
        "sdfFile": str(asset), "sdfBSDF": "ggx", "sdfUseSceneEnvMap": True,
        "sdfSkyLighting": True, "sdfSunEnabled": True, "sdfSunDirection": f.float3(*sun),
        "sdfSunIrradiance": f.float3(*rgb), "sdfSunSkyScale": 1.,
        "sdfGroundAlbedo": f.float3(*ground), "sdfGroundHalfExtent": extent,
        "useRussianRoulette": True, "russianRouletteStartBounce": 3, "seed": SEED,
    })
    if gp.properties.get("latticePairCapacity") != capacity:
        raise RuntimeError(f"Expected {name} to use {capacity} cached pairs.")
    if gp.properties.get("latticeMode") != lattice_mode or not np.allclose(gp.properties["latticeBaseEll"], base_ell):
        raise RuntimeError(f"Expected {name} lattice mode {lattice_mode} with base lengths {base_ell}.")
    return gp


def validate(name, width, samples, frames, lattice_mode=0):
    import falcor as f

    folder = ROOT / "Scene" / name
    height = max(1, round(width / SCENES[name][0]))
    app = f.Testbed(width=width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph(name)
    gp = create_pass(graph, folder, name, lattice_mode)
    if not gp.properties.get("tabulatedOctree"):
        raise RuntimeError("Expected tabulatedOctree to be enabled by default.")
    band = gp.properties.get("tabulatedOctreeSigma")
    if band != 3.0:
        raise RuntimeError(f"Expected the default tabulatedOctreeSigma to be 3, got {band}.")
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(folder / f"{name}.pyscene")
    app.scene.camera.aspectRatio = width / height
    app.frame()  # Initialize the scene before resetting to the paired seed.
    result = dict(scene=name, width=width, height=height, samples=samples, seed=SEED, tabulatedOctreeSigma=band,
                  latticeMode=lattice_mode, latticeBaseEll=gp.properties["latticeBaseEll"],
                  latticeSpacingInEll=gp.properties["latticeSpacingInEll"], kernelRadiusInEll=gp.properties["kernelRadiusInEll"],
                  latticePairCapacity=gp.properties["latticePairCapacity"])
    for mode in ("primary", "lit"):
        primary = mode == "primary"
        off = capture(app, graph, gp, primary, False, samples, height, width)
        on = capture(app, graph, gp, primary, True, samples, height, width)
        result[mode] = compare(off, on, primary)
        del off, on
        result[mode]["gpu"] = benchmark(app, gp, primary, frames)
        print(name, mode, result[mode], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = name + (f"-lattice{lattice_mode}" if lattice_mode else "")
    (OUT / f"{stem}.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, action="append", help="Repeat to select multiple scenes. Default is all four.")
    parser.add_argument("--lattice-mode", type=int, choices=(0, 1, 2), default=0,
                        help="Compare octree off/on in mode 0 (single), 1 (Tungsten) or 2 (gradient variance matching).")
    parser.add_argument("--width", type=int, default=96, help="Keep each scene's camera aspect ratio.")
    parser.add_argument("--samples", type=int, default=4, help="Paired frames for pixel comparisons.")
    parser.add_argument("--frames", type=int, default=9, help="Timed frames per mode in each of two rounds.")
    args = parser.parse_args()
    if min(args.width, args.samples, args.frames) < 1:
        parser.error("Width, samples and frames must be positive.")
    scenes = args.scene or list(SCENES)
    if len(scenes) == 1:
        validate(scenes[0], args.width, args.samples, args.frames, args.lattice_mode)
    else:
        # Release all D3D12 resources between the large assets.
        for name in scenes:
            subprocess.run([sys.executable, "-B", __file__, "--scene", name, "--width", str(args.width),
                            "--samples", str(args.samples), "--frames", str(args.frames),
                            "--lattice-mode", str(args.lattice_mode)], check=True)
