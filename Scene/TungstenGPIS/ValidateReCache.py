"""Time and validate ReCacheGPISPass on the converted Tungsten fields.

Run from Falcor with the Release build and its matching Python interpreter.
    python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --reference --png
    python -B Scene/TungstenGPIS/ValidateReCache.py DragonGPIS --march3d --primary --check-step --png

Times cover one full GPU pass per spp. Setup, readback, averaging, validation
and PNG encoding take place outside the capture. --reference disables only the
realization flags. It still traces the same cached field in the same static band.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from DenoiseReport import display, png
from ValidateOctree import ROOT, SCENES, SEED, compare

SCENES = dict(SCENES, ReCacheCloud=(2., (0, 1, 0), (0.,)*3, (0.,)*3, 1.))


def timings(app, args, skip=True):
    profiler = app.profiler
    profiler.enabled, profiler.paused = True, False
    for _ in range(args.warmup):
        app.frame()
    # Falcor's first capture frame only initializes the timestamp lanes.
    profiler.start_capture(args.frames + 1)
    for _ in range(args.frames + 1):
        app.frame()
    events = profiler.end_capture()["events"]
    profiler.enabled = False
    result = {}
    labels = ("GPIS", "ReCacheTrace") if args.march3d else ("GPIS", "ReCacheCorners", "ReCacheFlags", "ReCacheTrace")
    if args.march3d and any(k.endswith(("/ReCacheCorners/gpu_time", "/ReCacheFlags/gpu_time")) for k in events):
        raise RuntimeError("Direct 3D mode should not run any cache generation passes")
    for label in labels:
        matches = [v["records"] for k, v in events.items() if k.endswith(f"/{label}/gpu_time")]
        if not matches and ((args.freeze and label in ("ReCacheCorners", "ReCacheFlags")) or
                            (not skip and label == "ReCacheFlags")):
            continue
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {label} event in {list(events)}")
        ms = np.asarray(matches[0], dtype=np.float64)
        if ms.size != args.frames or not np.isfinite(ms).all() or ms.min() <= 0:
            raise RuntimeError(f"Invalid {label} GPU timings {ms}")
        result[label] = dict(raw_ms=ms.tolist(), median_ms=float(np.median(ms)),
                             mean_ms=float(ms.mean()), min_ms=float(ms.min()), max_ms=float(ms.max()))
    print("Median GPU ms/spp", {k: round(v["median_ms"], 4) for k, v in result.items()}, flush=True)
    return result


def run(args):
    release = ROOT / "build/windows-vs2022/bin/Release"
    os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(release / "python"))
    if os.name == "nt":
        dll_directory = os.add_dll_directory(str(release))  # Keep the handle alive during the run.
    import falcor as f

    name, w, h = args.scene, args.width, args.height
    cloud = name == "ReCacheCloud"
    folder = ROOT / ("build" if cloud else "Scene") / name
    asset = (folder / (name + ".gpis")).resolve(strict=True)
    _, sun, rgb, ground, extent = SCENES[name]
    settings = dict(kappa=args.kappa, band=args.band, seed=args.seed,
                    skipEmpty=True, maxScatters=args.max_scatters, freezeRealization=args.freeze,
                    voxelSlope=not args.tile_bound,
                    importanceSampleEnv=cloud and not args.cosine_env,
                    sdfUseSceneEnvMap=True, sdfSkyLighting=True, sdfSunSkyScale=1.,
                    sdfSunEnabled=not (args.primary or args.dragon_quad or cloud),
                    sdfGroundEnabled=not (args.primary or cloud), useMIS=True,
                    sdfBSDF="conductor" if args.dragon_quad else ("lambert" if cloud else "ggx"),
                    quadSize=1. if args.dragon_quad else 0.,
                    sdfPrimaryAlbedo=args.primary, sdfPrimaryDistance=args.primary)
    if args.march3d:
        for k in ("kappa", "band", "voxelSlope", "skipEmpty"):
            del settings[k]
        settings.update(march3D=True, marchShared=args.march_shared, marchStepInEll=args.step_in_ell)
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=w, height=h, create_window=False, device=device)
    app.load_scene(folder / (name + ".pyscene"))
    app.scene.camera.aspectRatio = w / h
    graph = app.create_render_graph("ReCacheValidation")
    gp = graph.create_pass("GPIS", "ReCacheGPISPass", dict(
        **settings, sdfFile=str(asset), sdfSunDirection=f.float3(*sun),
        sdfSunIrradiance=f.float3(*rgb), sdfGroundHalfExtent=extent, sdfGroundAlbedo=f.float3(*ground)))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    props = gp.properties
    for key, value in settings.items():
        expected = float(np.float32(value)) if isinstance(value, float) else value
        if key not in props or props[key] != expected:
            raise RuntimeError(f"Unexpected {key} value {props.get(key)}, requested {value}")

    info = dict(scene=name, width=w, height=h, field=str(asset), settings=settings,
                sun=sun, sunRGB=rgb, ground=ground, extent=extent,
                gpu=device.info.adapter_name, api=device.info.api_name,
                warmup=args.warmup, frames=args.frames, spp=args.spp)
    if args.dragon_quad:
        info["quad"] = dict(center=[0,5,0], power=[300]*3, normal=[0,-1,0], side=1)
    print(name, w, h, info["gpu"], info["api"], flush=True)
    info["gpu_ms_per_spp"] = timings(app, args)

    def reset(frozen, skip=True):
        # Reset the sample index even when settings already have their target values.
        gp.set_properties(dict(seed=args.seed ^ 1))
        gp.set_properties(dict(seed=args.seed, freezeRealization=frozen, skipEmpty=skip))
        actual = gp.properties
        if actual["seed"] != args.seed or actual["freezeRealization"] != frozen or actual["skipEmpty"] != skip:
            raise RuntimeError("Failed to configure replay settings")

    def read():
        app.frame()
        a = graph.get_output("GPIS.color").to_numpy().reshape(h, w, 4)
        if not np.isfinite(a).all():
            raise RuntimeError("Non-finite GPIS samples")
        return a.copy()

    # Accumulate on the host only after timing. Store at most a few raw frames
    # for paired checks even if the requested preview has thousands of samples.
    reset(args.freeze)
    n = max(2, min(args.spp, args.check_spp) if args.reference else 2)
    samples = np.empty((n, h, w, 4), dtype=np.float32)
    average = np.zeros((h, w, 3), dtype=np.float64)
    hits, depths = 0, 0.0
    for i in range(max(n, args.spp)):
        image = read()
        if i < n:
            samples[i] = image
        if i < args.spp:
            average += image[..., :3]
            if args.primary:
                hit = image[..., 3] >= 0
                hits += int(hit.sum())
                depths += float(image[..., 3][hit].sum(dtype=np.float64))
    average /= args.spp
    if args.primary:
        if not hits:
            raise RuntimeError("No GPIS hits")
        info.update(coverage=hits / (args.spp * w * h), mean_hit_depth=depths / hits)
    info["mean_rgb"] = average.mean(axis=(0, 1)).tolist()
    info["mean_y"] = float(np.dot(info["mean_rgb"], [.2126, .7152, .0722]))
    if info["mean_y"] <= 0:
        raise RuntimeError("Empty GPIS result")
    reset(args.freeze)
    np.testing.assert_array_equal(read(), samples[0], err_msg="Seed replay failed")
    # Identical path seeds and camera jitter on the second frame. Only the
    # realization index changes. A different pixel alone across frames would
    # also be explained by ordinary camera jitter or path sampling.
    reset(not args.freeze)
    np.testing.assert_array_equal(read(), samples[0], err_msg="Frozen first realization differs")
    changed = int(np.any(read() != samples[1], axis=-1).sum())
    if not changed:
        raise RuntimeError("Changing the realization had no effect at fixed path seeds")
    info.update(replay_exact=True, changed_pixels_by_resampling=changed)
    print("Validation", info["mean_y"], "mean Y,", changed, "pixels affected by resampling", flush=True)

    if args.reference:
        reset(args.freeze, skip=False)
        reference = np.empty_like(samples)
        for frame in reference:
            frame[:] = read()
        info["without_flags"] = dict(frames=n, **compare(reference, samples, args.primary))
        print("Without realization culling", info["without_flags"], flush=True)
        reset(args.freeze, skip=False)
        info["without_flags"]["gpu_ms_per_spp"] = timings(app, args, skip=False)

    if args.check_step:
        def depths(step):
            gp.set_properties(dict(marchStepInEll=step))
            reset(args.freeze)
            return np.stack([read()[..., 3].copy() for _ in range(args.check_spp)])

        a, b = depths(args.step_in_ell), depths(args.step_in_ell / 2)
        ma, mb = a >= 0, b >= 0
        error = np.abs(a[ma & mb] - b[ma & mb])
        if not error.size:
            raise RuntimeError("No paired hits to compare")
        info["step_check"] = dict(
            rays=int(a.size), coarse_hits=int(ma.sum()), fine_hits=int(mb.sum()),
            coarse_only=int((ma & ~mb).sum()), fine_only=int((mb & ~ma).sum()),
            mean_abs_distance=float(error.mean()), max_abs_distance=float(error.max()),
            p99_abs_distance=float(np.percentile(error, 99)))
        print("Paired first hits after halving step", info["step_check"], flush=True)

    if args.compare_bounds:
        # Both variants use exactly the same cached 3D field. They can sample
        # different locations when the minimum step is the mean grid spacing.
        gp.set_properties(dict(voxelSlope=False))
        reset(args.freeze)
        tile = timings(app, args)
        gp.set_properties(dict(sdfPrimaryAlbedo=True, sdfPrimaryDistance=True))
        reset(args.freeze)
        ref = np.stack([read() for _ in range(args.check_spp)])
        gp.set_properties(dict(voxelSlope=True))
        reset(args.freeze)
        test = np.stack([read() for _ in range(args.check_spp)])
        diffs = compare(ref, test, True)
        diffs["voxel_only_hits"] = diffs.pop("octree_only_hits")
        info["tile_bound"] = dict(gpu_ms_per_spp=tile, primary_comparison=diffs, frames=args.check_spp)
        print("Tile vs voxel bound at first hit", diffs, flush=True)

    label = "primary" if args.primary else "lit"
    if args.dragon_quad:
        label += "-quad"
    if args.freeze:
        label += "-frozen"
    if args.tile_bound:
        label += "-tile"
    if args.cosine_env:
        label += "-cosine"
    stem = f"{name}_{w}x{h}_{label}_k{args.kappa:g}_b{args.band:g}_s{args.max_scatters}"
    if args.march3d:
        mode = "shared" if args.march_shared else "per-path"
        stem = f"{name}_{w}x{h}_{label}_{mode}_dt{args.step_in_ell:g}_s{args.max_scatters}_{args.spp}spp"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.save_linear:
        np.save(args.out / (stem + ".npy"), average.astype(np.float32))
    if args.png:
        png(average if args.primary else display(average), args.out / (stem + ".png"))
    report = args.out / (stem + ".json")
    report.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print(report, flush=True)
    if args.reference and info["without_flags"]["changed_fraction"]:
        raise RuntimeError("Disabling realization flags changed raw samples. See the JSON report.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", nargs="?", default="DragonGPIS", choices=tuple(SCENES))
    p.add_argument("--width", type=int, help="Default 1024, or 64 for expensive March3D")
    p.add_argument("--march3d", action="store_true", help="Uncached 3D evaluation with one field per path")
    p.add_argument("--march-shared", action="store_true", help="March3D control with the same global seed as ReCache")
    p.add_argument("--step-in-ell", type=float, help="March3D step relative to the object's minimum ell (default 0.125)")
    p.add_argument("--check-step", action="store_true", help="Compare paired primary distances at half the step")
    p.add_argument("--save-linear", action="store_true", help="Save mean linear RGB in a float32 NumPy file")
    p.add_argument("--height", type=int, help="Defaults to the scene aspect ratio")
    p.add_argument("--frames", type=int, default=16, help="Timed samples per pixel")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--spp", type=int, default=4, help="Untimed samples per pixel for mean and optional preview")
    p.add_argument("--max-scatters", type=int, default=2)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--band", type=float, help="Cache only (default 3)")
    p.add_argument("--kappa", type=float, help="Default 2, CoffeeMug 1 for memory use")
    p.add_argument("--dragon-quad", action="store_true", help="Use the Dragon conductor and one square light of power 300")
    p.add_argument("--cosine-env", action="store_true", help="Use cosine-weighted environment proposals for Cloud")
    p.add_argument("--primary", action="store_true", help="First-hit albedo and distance, without ground")
    p.add_argument("--reference", action="store_true", help="Compare raw samples with realization culling disabled")
    p.add_argument("--check-spp", type=int, default=4, help="Maximum samples to compare with --reference, at least 2")
    p.add_argument("--freeze", action="store_true", help="Time traversal of one frozen realization")
    bounds = p.add_mutually_exclusive_group()
    bounds.add_argument("--tile-bound", action="store_true", help="Use the paper's tile bound for mean gradients")
    bounds.add_argument("--compare-bounds", action="store_true", help="Time tile bounds too and compare first hits")
    p.add_argument("--png", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.check_step and not (args.march3d and args.primary):
        p.error("--check-step requires --march3d --primary")
    if not args.march3d and (args.march_shared or args.step_in_ell is not None):
        p.error("--march-shared and --step-in-ell require --march3d")
    if args.march3d and (args.reference or args.tile_bound or args.compare_bounds or args.kappa is not None or args.band is not None):
        p.error("March3D does not use cache flags, tiles, kappa or band clipping")
    if args.step_in_ell is None:
        args.step_in_ell = .125
    if not np.isfinite(args.step_in_ell) or args.step_in_ell <= 0:
        p.error("Use a positive finite --step-in-ell")
    if args.width is None:
        args.width = 64 if args.march3d else 1024
    if args.out is None:
        args.out = ROOT / ("build/March3D" if args.march3d else "build/ReCache")
    if args.band is None:
        args.band = 3.
    if args.dragon_quad and args.scene != "DragonGPIS":
        p.error("--dragon-quad requires DragonGPIS")
    if args.cosine_env and args.scene != "ReCacheCloud":
        p.error("--cosine-env requires ReCacheCloud")
    if args.kappa is None:
        args.kappa = 1. if args.scene == "CoffeeMug" else 2.
    if args.height is None:
        args.height = round(args.width / SCENES[args.scene][0])
    if min(args.width, args.height, args.warmup, args.spp, args.frames, args.max_scatters) < 1 or args.check_spp < 2:
        p.error("Use positive dimensions and sample counts, and at least two --check-spp.")
    if not 0 <= args.seed <= 0xffffffff:
        p.error("Use a uint32 seed.")
    if not np.isfinite([args.band, args.kappa]).all() or args.band <= 0 or args.kappa < .25:
        p.error("Use a positive finite --band and finite --kappa >= 0.25.")
    run(args)


if __name__ == "__main__":
    main()
