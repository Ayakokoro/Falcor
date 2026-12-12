"""Render independent high-SPP GPIS references and paired denoiser checkpoints.

Run from the Falcor root in the Release Python environment. Use --reference-only
or --low-only to refresh one set of results. --reuse-sunrise checks the cached
1024 spp cloud-bank experiment against the current renderer before importing it.
"""
import argparse
import json
from pathlib import Path
import re
from runpy import run_path
import time

import numpy as np

from ValidateOctree import ROOT, SCENES, SEED, create_pass

OUT = ROOT / "build/TungstenGPIS/denoise"
CLOUD = ROOT / "Scene/MountainCloud"
SUNRISE = ROOT / "build/sunrise"
CHECKPOINTS = (1, 4, 16, 32)
OFFSET = 1_000_000
GUIDES = ("color", "normalDepth", "albedoRoughness", "hitInfo")
CLOUD_SCENES = ("SunriseDefault", "Sunrise")


def make_graph(app, name, seed, low):
    graph = app.create_render_graph("Denoise" + name)
    if name in CLOUD_SCENES:
        if not (SUNRISE / "phase/raw.vdb").is_file():
            run_path(str(CLOUD / "ValidateSunrisePhase.py"))["bake_unfiltered_cloud"]()
        sunrise = run_path(str(CLOUD / "RenderSunrise.py"))["sunrise_graph"]
        sunrise(graph=graph, budget=0., seed=seed, cloud=SUNRISE / "phase/raw.vdb",
                density_first=True, refine_roots=True, band=0.)
        gp = graph.get_pass("GPIS")
        if name == "Sunrise":
            # Preserve the existing short-length reference's 0.0025 world step.
            gp.set_properties({"cloudCorrelationLength": .0065, "latticeSpacingInEll": .0025/.0065})
        else:
            gp.set_properties({"latticeSpacingInEll": .5})
        scene_file = CLOUD / "Sunrise.pyscene"
        keys = ("cloudCorrelationLength", "densityFirst", "refineDensityRoots", "randomLatticePhase",
                "cloudAmplitude", "cloudExtinctionScale", "correlationLength", "clipmapUpdateBudgetMs",
                "clipmapLevels", "clipmapResolution", "fieldBandSigma")
    else:
        folder = ROOT / "Scene" / name
        gp = create_pass(graph, folder, name, lattice_mode=2)
        gp.set_properties({"sdfGroundEnabled": True, "tabulatedOctree": True, "tabulatedOctreeSigma": 3.,
                           "seed": seed})
        scene_file = folder / (name + ".pyscene")
        keys = ("latticeMode", "latticeBaseEll", "latticePairCapacity", "tabulatedOctree", "tabulatedOctreeSigma")
    graph.mark_output("GPIS.color")
    if low:
        for mode in ("plain", "guided"):
            graph.create_pass(mode, "GPISDenoisePass", {"mode": mode})
            for channel in GUIDES:
                graph.add_edge("GPIS." + channel, mode + "." + channel)
            graph.mark_output(mode + ".raw")
            graph.mark_output(mode + ".output")
    elif name not in CLOUD_SCENES:
        graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
        graph.add_edge("GPIS.color", "Accumulate.input")
    if not low:
        graph.mark_output("Accumulate.output")
    app.render_graph = graph
    app.load_scene(scene_file)
    props = gp.properties
    return graph, gp, {k: props[k] for k in (*keys, "latticeSpacingInEll", "kernelRadiusInEll")}


def read(graph, key, width, height):
    values = graph.get_output(key).to_numpy().reshape(height, width, 4)
    rgb = values[..., :3].astype(np.float32, copy=True)
    if not np.isfinite(rgb).all() or rgb.max() <= 0:
        raise ValueError(f"Invalid radiance in {key}")
    return rgb


def cached_sunrise(meta, first):
    folder = SUNRISE / "ell0065"
    info = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    for k in ("width", "height", "samples", "seed"):
        if info[k] != meta[k]:
            raise ValueError(f"Cached Sunrise {k} mismatch")
    settings = meta["settings"]
    expected = dict(info["gpis_options"], cloudCorrelationLength=info["new"]["cloud_length"],
                    latticeSpacingInEll=info["new"]["latticeSpacingInEll"], clipmapLevels=info["clipmap_levels"],
                    clipmapResolution=info["nodes_per_axis"], cloudExtinctionScale=info["cloud_extinction_scale"],
                    cloudAmplitude=info["cloud_amplitude"], correlationLength=info["terrain_length"])
    if info["source"] != "build/sunrise/phase/raw.vdb" or any(
            not np.isclose(settings[k], v) for k, v in expected.items()):
        raise ValueError("Cached Sunrise settings mismatch")
    log = (folder / "sunrise.log").read_bytes()
    log = log.decode("utf-16" if log.startswith(b"\xff\xfe") else "utf-8", errors="replace")
    match = re.search(r"^1 spp, .*mean RGB \[([^\]]+)\]", log, re.MULTILINE)
    if not match or not np.allclose(first.mean(axis=(0, 1)), np.fromstring(match[1], sep=" "), atol=2.e-5, rtol=0):
        raise ValueError(f"Cached first sample disagrees with this build: {first.mean(axis=(0, 1))}")
    ref = np.load(folder / "sunrise.npy")
    if (ref.shape != first.shape or not np.isfinite(ref).all()
            or not np.allclose(ref.mean(axis=(0, 1), dtype=np.float64), info["frame"]["new"]["mean_RGB"])):
        raise ValueError("Cached Sunrise image is inconsistent with its metrics")
    meta.update(source="build/sunrise/ell0065/sunrise.npy", first_sample_rgb=first.mean(axis=(0, 1)).tolist())
    return ref.astype(np.float32)


def timings(app, gp, seed, frames):
    """Time individual passes after image capture, with no intervening readbacks."""
    gp.set_properties({"seed": seed})
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    for _ in range(5):
        app.frame()
    profiler.start_capture(frames + 1)
    for _ in range(frames + 1):
        app.frame()
    events = profiler.end_capture()["events"]
    profiler.enabled = False
    medians = {}
    for key in ("GPIS", "plain", "guided"):
        values = next(v["records"] for k, v in events.items() if k.endswith(f"/{key}/gpu_time"))
        if len(values) != frames or not np.isfinite(values).all() or min(values) <= 0:
            raise RuntimeError(f"Invalid {key} GPU timestamps {values}")
        medians[key] = float(np.median(values))
    return medians


def capture(args, low):
    import falcor as f

    name, width = args.scene, args.width
    height = round(width / (16/9 if name in CLOUD_SCENES else SCENES[name][0]))
    dest = args.output / name
    dest.mkdir(parents=True, exist_ok=True)
    # Sunrise's existing high-SPP capture starts at SEED. Keep low-SPP frames
    # disjoint from it. The tabulated scenes retain the LOD study's low-SPP seed.
    low_seed, reference_seed = (SEED + OFFSET, SEED) if name in CLOUD_SCENES else (SEED, SEED + OFFSET)
    seed = low_seed if low else reference_seed
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=width, height=height, create_window=False, device=device)
    graph, gp, settings = make_graph(app, name, seed, low)
    app.scene.camera.aspectRatio = width / height
    samples = CHECKPOINTS if low else args.reference_samples
    meta = dict(scene=name, width=width, height=height, seed=seed, samples=samples,
                settings=settings, source="LatticeGPISPass")
    phase = "low" if low else "reference"
    print(name, phase, width, height, seed, settings, flush=True)
    # The zero budget completes the full cloud clipmap before the first sample.
    # Reset after the warm-up so both the GPIS stream and accumulators start at index 0.
    app.frame()
    gp.set_properties({"seed": seed})
    start = time.perf_counter()
    if low:
        total = np.zeros((height, width, 3), dtype=np.float64)
        errors = []
        for i in range(1, CHECKPOINTS[-1] + 1):
            app.frame()
            total += read(graph, "GPIS.color", width, height)
            raw = read(graph, "guided.raw", width, height)
            other = read(graph, "plain.raw", width, height)
            if not np.array_equal(raw, other):
                raise RuntimeError("The two modes accumulated different samples")
            np.testing.assert_allclose(raw, total/i, atol=2.e-6, rtol=1.e-5, err_msg=f"Raw mean at {i} spp")
            errors.append(float(np.max(np.abs(raw - total/i))))
            if i in CHECKPOINTS:
                plain = read(graph, "plain.output", width, height)
                guided = read(graph, "guided.output", width, height)
                np.savez(dest / f"{i}.npz", raw=raw, plain=plain, guided=guided)
                print(f"{name} {i} spp, raw mean checked, {time.perf_counter()-start:.2f}s", flush=True)
        meta.update(max_raw_abs_error=max(errors))
        if args.frames:
            meta.update(timing_frames=args.frames, timing_warmup=5, gpu_ms=timings(app, gp, seed, args.frames))
            print(name, "GPU medians (ms)", meta["gpu_ms"], flush=True)
    else:
        if args.reuse_sunrise:
            app.frame()
            ref = cached_sunrise(meta, read(graph, "GPIS.color", width, height))
        else:
            for i in range(1, samples + 1):
                app.frame()
                if i == 1 or i % 128 == 0 or i == samples:
                    ref = read(graph, "Accumulate.output", width, height)
                    print(f"{name} reference {i} spp, {time.perf_counter()-start:.2f}s", flush=True)
        np.savez(dest / "reference.npz", reference=ref)
    (dest / (phase + ".json")).write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    print(dest, phase, "complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["DragonGPIS", "ChessSet", *CLOUD_SCENES], required=True)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--reference-samples", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=8, help="Frames for measuring low-SPP pass times, 0 to skip.")
    parser.add_argument("--output", type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference-only", action="store_true")
    mode.add_argument("--low-only", action="store_true")
    parser.add_argument("--reuse-sunrise", action="store_true", help="Use the matched 1024-spp Sunrise reference if available.")
    args = parser.parse_args()
    if args.width < 2 or not CHECKPOINTS[-1] < args.reference_samples <= OFFSET:
        parser.error("Expected width >= 2 and 32 < reference-samples <= 1000000.")
    if args.frames < 0:
        parser.error("Expected nonnegative --frames.")
    if args.reuse_sunrise and (args.scene != "Sunrise" or args.width != 512 or args.reference_samples != 1024):
        parser.error("--reuse-sunrise requires --scene Sunrise --width 512 --reference-samples 1024.")
    if not args.low_only:
        capture(args, False)
    if not args.reference_only:
        capture(args, True)


if __name__ == "__main__":
    main()
