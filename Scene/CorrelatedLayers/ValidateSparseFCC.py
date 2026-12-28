"""Replay dense and adaptive FCC caches with identical path and field seeds.

    python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene Iris --lit --tile-size 4 --band 100000 --require-close
    python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene DragonGPIS --band 3 --width 192 --spp 8 --lit
    python -B Scene/CorrelatedLayers/ValidateSparseFCC.py --scene ChessSet --filter compact --lit

Iris has a smooth 4d..16d length profile or a single 4d level with
--stationary. A very large band keeps even
far-away positive-sigma tiles to isolate refinement from statistical culling.
For fields that exceed the dense allocation limit, use --sparse-only for timing.
This comparison isolates allocation and static clipping. ValidateFCCSkipping.py
separately measures the two runtime accelerators with the sparse layout fixed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from Fields import ROOT, HERE, SEED, falcor
from ValidateFCC import CLOSE, compare, field_path, png, srgb, summarize
from ValidateOctree import SCENES


def timings(app, args):
    profiler = app.profiler
    profiler.enabled, profiler.paused = True, False
    try:
        for _ in range(args.warmup):
            app.frame()
        profiler.start_capture(args.frames + 1)
        for _ in range(args.frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
    finally:
        profiler.enabled = False
    result = {}
    for name in ("GPIS", "FCCGenerate", "ReCacheTrace"):
        rows = [v["records"] for k, v in events.items() if k.endswith(f"/{name}/gpu_time")]
        if len(rows) != 1:
            raise RuntimeError(f"Expected one {name} event in {list(events)}")
        ms = np.asarray(rows[0], dtype=float)
        if ms.size != args.frames or not np.isfinite(ms).all() or ms.min() < 0:
            raise RuntimeError(f"Invalid {name} times {ms}")
        result[name] = dict(raw_ms=ms.tolist(), median_ms=float(np.median(ms)))
    if result["GPIS"]["median_ms"] <= 0:
        raise RuntimeError("Missing pass duration")
    return result


def capture(app, graph, gp, args, primary, sparse):
    settings = dict(fccSparse=sparse, fccTileSize=args.tile_size, band=args.band, seed=args.seed,
                    fccRealizationCull=False, fccAdaptive=False, fccPieceCache=False, fccHierarchy=False,
                    sdfPrimaryNormals=primary,
                    sdfPrimaryDistance=primary, sdfGroundEnabled=not primary, sdfSunEnabled=not primary)
    gp.set_properties(settings)
    for key, value in settings.items():
        if gp.properties.get(key) != value:
            raise RuntimeError(f"Unexpected {key}={gp.properties.get(key)}, expected {value}")

    def read():
        app.frame()
        pixels = graph.get_output("GPIS.color").to_numpy().reshape(args.height, args.width, 4)
        if not np.isfinite(pixels).all():
            raise RuntimeError("Non-finite FCC pixels")
        return pixels

    # Allocate the cache before profiling. Rewind both seed streams afterward.
    first = read().copy()
    gpu = timings(app, args)
    gp.set_properties(dict(seed=args.seed ^ 1))
    gp.set_properties(dict(seed=args.seed))
    samples = np.empty((args.spp, *first.shape), dtype=np.float32)
    for image in samples:
        image[:] = read()
    np.testing.assert_array_equal(first, samples[0], err_msg="Seed replay failed")
    return samples, dict(settings=settings, gpu_ms_per_spp=gpu, replay_exact=True)


def primary_stats(samples, label, folder, arrays):
    depth, normal = samples[..., 3], samples[..., :3]
    hit = depth >= 0
    if np.any(depth[~hit] != -1) or np.any(normal[~hit] != 0):
        raise RuntimeError(f"Invalid miss data for {label}")
    if not np.allclose(np.linalg.norm(normal[hit], axis=-1), 1., atol=1e-5):
        raise RuntimeError(f"Invalid signed normals for {label}")
    count = hit.sum(axis=0)
    denom = np.maximum(count, 1)
    arrays[label + "_distance"] = np.where(hit, depth, 0).sum(axis=0, dtype=float) / denom
    normals = arrays[label + "_normal"] = normal.sum(axis=0, dtype=float) / denom[..., None]
    t = arrays[label + "_T"] = (~hit).mean(axis=0)
    png(srgb(np.repeat(t[..., None], 3, axis=-1)), folder / (label + "-T.png"))
    png((.5 + .5 * normals) * (count > 0)[..., None], folder / (label + "-normal.png"))
    return dict(hits=int(hit.sum()), misses=int((~hit).sum()), transmittance=float(t.mean()),
                mean_hit_distance=float(depth[hit].mean(dtype=float)) if hit.any() else None)


def paired(a, b, primary):
    if not primary:
        return compare(a, b, False)
    x, y = a[..., 3] >= 0, b[..., 3] >= 0
    common = x & y
    if common.any():
        stats = compare(a, b, True)
    else:
        changed = int((x != y).sum())
        stats = dict(samples=x.size, changed=changed, mask_mismatches=changed, paired_hits=0,
                     distance=None, normal_degrees=None, normal_components=None, close=False)
    stats.update(reference_only_hits=int((x & ~y).sum()), sparse_only_hits=int((y & ~x).sum()))
    return stats


def run(args):
    iris = args.scene == "Iris"
    if iris:
        folder, field = HERE, field_path(4, varying=not args.stationary)
        aspect, sun, light, ground, extent = 1., (-.63, .68, .6), (7.5, 7.1, 6.9), (.075, .135, .19), 1000.
    else:
        folder = ROOT / "Scene" / args.scene
        field = (folder / (args.scene + ".gpis")).resolve(strict=True)
        aspect, sun, light, ground, extent = SCENES[args.scene]
    args.height = max(1, round(args.width / aspect))
    f = falcor()
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / (args.scene + ".pyscene"))
    app.scene.camera.aspectRatio = args.width / args.height
    if iris:
        app.scene.camera.frameHeight, app.scene.camera.focalLength = 36., 92.
    graph = app.create_render_graph("SparseFCC")
    gp = graph.create_pass("GPIS", "ReCacheGPISPass", dict(
        sdfFile=str(field), fccMode="cached", fccFilter=args.filter, fccSparse=True, seed=args.seed,
        maxScatters=2, sdfBSDF="lambert" if iris else "ggx", useNEE=not iris, useMIS=not iris,
        sdfUseSceneEnvMap=not iris, sdfSkyLighting=True, sdfSunSkyScale=.3 if iris else 1.,
        sdfSunDirection=f.float3(*sun), sdfSunIrradiance=f.float3(*light),
        sdfGroundHalfExtent=extent, sdfGroundAlbedo=f.float3(*ground)))
    graph.mark_output("GPIS.color")
    app.render_graph = graph

    modes = ("sparse",) if args.sparse_only else ("dense", "sparse")
    tag = f"{args.filter}-{args.width}-{args.spp}spp-{args.seed}-b{args.band:g}-t{args.tile_size}"
    if args.stationary:
        tag += "-stationary"
    if args.sparse_only:
        tag += "-only"
    out = args.out / args.scene / (tag + ("-lit" if args.lit else ""))
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scene=args.scene, field=str(field), width=args.width, height=args.height, spp=args.spp,
                  filter=args.filter, seed=args.seed, warmup=args.warmup, frames=args.frames,
                  gpu=app.device.info.adapter_name, api=app.device.info.api_name, paired_tolerance=CLOSE,
                  band=args.band, tile_size=args.tile_size, stationary_iris=args.stationary, reference=None if args.sparse_only else "dense")
    arrays = {}
    for stage in (("primary", "lit") if args.lit else ("primary",)):
        primary = stage == "primary"
        rows = report[stage] = {}
        baseline = None
        for name in modes:
            print(args.scene, stage, name, "band", args.band, "tile", args.tile_size, flush=True)
            samples, row = capture(app, graph, gp, args, primary, name == "sparse")
            row.update(primary_stats(samples, name, out, arrays) if primary else
                       summarize(samples, False, name, out, arrays))
            rows[name] = row
            print("Median ms/spp", {k: v["median_ms"] for k, v in row["gpu_ms_per_spp"].items()}, flush=True)
            if name == "dense":
                baseline = samples
            elif baseline is not None:
                rows["paired"] = paired(baseline, samples, primary)
                rows["speedup"] = (rows["dense"]["gpu_ms_per_spp"]["GPIS"]["median_ms"] /
                                   row["gpu_ms_per_spp"]["GPIS"]["median_ms"])
                print("Paired", rows["paired"], "speedup", rows["speedup"], flush=True)
            del samples
        del baseline
    np.savez_compressed(out / "means.npz", **arrays)
    path = out / "report.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(path, flush=True)
    if args.require_close and any(not report[s]["paired"]["close"] for s in ("primary", "lit") if s in report):
        raise RuntimeError(f"Sparse comparison exceeded tolerance. See {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=("Iris", *SCENES), default="Iris")
    parser.add_argument("--filter", choices=("gaussian", "compact"), default="gaussian")
    parser.add_argument("--band", type=float, default=3.)
    parser.add_argument("--tile-size", type=int, default=16, help="Tile edge in finest Cartesian FCC steps")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--spp", type=int, default=4)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lit", action="store_true")
    parser.add_argument("--require-close", action="store_true", help="Apply ValidateFCC outlier tolerances")
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--stationary", action="store_true", help="Use the single-level Iris field with ell=4d")
    parser.add_argument("--out", type=Path, default=ROOT / "build/FCC/Sparse")
    args = parser.parse_args()
    if min(args.width, args.tile_size, args.spp, args.warmup, args.frames) < 1 or not 0 <= args.seed <= 0xffffffff:
        parser.error("Expected positive dimensions and counts and a uint32 seed")
    if args.tile_size > 256:
        parser.error("Expected tile size in [1, 256]")
    if args.stationary and args.scene != "Iris":
        parser.error("--stationary is an Iris preset")
    if not 0 < args.band <= np.finfo(np.float32).max or np.float32(args.band) <= 0:
        parser.error("Band must be positive and finite")
    args.band = float(np.float32(args.band))
    if args.sparse_only and args.require_close:
        parser.error("--require-close needs a reference")
    run(args)


if __name__ == "__main__":
    main()
