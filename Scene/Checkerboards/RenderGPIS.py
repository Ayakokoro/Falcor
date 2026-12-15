"""Render the same fields with Falcor's Lattice or Macrofacet GPIS pass."""
import argparse
import json
from pathlib import Path
from runpy import run_path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from BakeGPIS import COLORS, EDGE, OUT, ROOT, ROTATION
from RenderPT import SCENE, f, save

make_graph = run_path(str(ROOT/"scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]


def rotated(v):
    return f.float3(*(ROTATION @ np.array([v.x, v.y, v.z])))


def configure_camera(camera):
    camera.position = rotated(camera.position)
    camera.target = rotated(camera.target)
    camera.aspectRatio = 1.


def make_renderer(graph, asset, macro_steps=None, seed=20261024):
    if macro_steps is None:
        settings = dict(gridName="sdf", sdfLOD="filtered", sdfMaterialMode="mean")
    else:
        settings = dict(renderer="MacrofacetGPISPass", phase="lambert", tracking="integral",
                        tabulatedOctree=False, vdbStepsPerCell=macro_steps, maxBounces=20)
    return make_graph(
        graph=graph, sdfFile=str(asset.resolve(strict=True)), **settings,
        sdfGroundEnabled=True, sdfGroundHalfExtent=float(EDGE*.5),
        sdfGroundAlbedo=f.float3(.265, .29, .268), sdfUseSceneEnvMap=True,
        sdfSunEnabled=True, sdfSunDirection=rotated(f.float3(1.068, 1., 0.)),
        sdfSunIrradiance=f.float3(17.1, 12.35, 8.2), sdfSunSkyScale=1.,
        useRussianRoulette=True, russianRouletteStartBounce=3, seed=seed,
    )


def profile(app, frames):
    profiler = app.profiler
    profiler.enabled, profiler.paused = True, False
    try:
        for _ in range(10):
            app.frame()
        profiler.start_capture(frames+1)
        for _ in range(frames+1):
            app.frame()
        events = profiler.end_capture()["events"]
    finally:
        profiler.enabled = False
    times = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
    if len(times) != frames or min(times) <= 0 or not np.isfinite(times).all():
        raise RuntimeError(f"Invalid GPIS GPU times {times}")
    return list(map(float, times))


def render(app, folder, variant, n, samples, preview, macro_steps, frames=0, output=None):
    output = folder if output is None else output
    tag = "" if macro_steps is None else ("macro-" if macro_steps == 16 else f"macro{macro_steps}-")
    print(folder.name, tag+variant, n, f"{frames} frames at 1 spp" if frames else f"{samples} spp", flush=True)
    graph = make_renderer(app.create_render_graph(f"Checker-{folder.name}-{tag}{variant}"),
                          folder/(variant+".vdb"), macro_steps)
    if frames:
        app.render_graph = graph
        times = profile(app, frames)
        print("GPIS GPU median (ms)", np.median(times), flush=True)
        return tag+variant, times
    graph.mark_output("Accumulate.output")
    if not preview and macro_steps is not None:
        graph.create_pass("First", "AccumulatePass", dict(precisionMode="Single"))
        graph.add_edge("GPIS.firstHit", "First.input")
        graph.mark_output("First.output")
    elif not preview:
        graph.mark_output("GPIS.hitInfo")
        graph.mark_output("GPIS.albedoRoughness")
    app.render_graph = graph
    app.frame()
    graph.get_pass("Accumulate").reset()
    if not preview and macro_steps is not None:
        graph.get_pass("First").reset()
    first = np.zeros((n, n, 3), np.float64)
    for _ in range(samples):
        app.frame()
        if not preview and macro_steps is None:
            # Use the same random first hit for radiance and material statistics.
            hit = graph.get_output("GPIS.hitInfo").to_numpy().reshape(n, n, 4)[..., 0] > .5
            rgb = graph.get_output("GPIS.albedoRoughness").to_numpy().reshape(n, n, 4)
            first[..., 0] += hit * rgb[..., 0] / COLORS[0, 0]
            first[..., 1] += hit * rgb[..., 1] / COLORS[1, 1]
            first[..., 2] += ~hit
    rgb = graph.get_output("Accumulate.output").to_numpy().reshape(n, n, 4)[..., :3]
    stem = tag + (f"{variant}-{n}px" if preview else variant)
    save(output/(stem+".png"), rgb)
    if not preview:
        if macro_steps is not None:
            guide = graph.get_output("First.output").to_numpy().reshape(n, n, 4)
            first[..., 0] = guide[..., 0]/COLORS[0, 0]
            first[..., 1] = guide[..., 1]/COLORS[1, 1]
            first[..., 2] = 1.-guide[..., 3]
        else:
            first /= samples
        if not np.isfinite(first).all() or not np.allclose(first.sum(-1), 1., atol=.002):
            raise RuntimeError(f"Unexpected material weights {first.sum(-1).min()}..{first.sum(-1).max()}")
        np.save(output/(stem+"-first.npy"), first.astype(np.float32))
        print("Mean first-hit weights (red, green, transmittance)", first.mean((0, 1)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, nargs="+", default=[16, 64], help="Effective field resolutions")
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--renderer", choices=["lattice", "macrofacet", "both"], default="both")
    p.add_argument("--macro-steps", type=int, default=16, help="Midpoint integration steps per voxel segment.")
    p.add_argument("--preview", type=int, help="Render an additional enlarged view without guide readback.")
    p.add_argument("--profile", type=int, default=0, help="Only time the GPIS pass, with this many 1 spp frames at --preview or 256 px.")
    variants = ["prior", "fit", "refined"]
    p.add_argument("--variant", nargs="+", choices=variants+["joint", "signed"], default=variants)
    args = p.parse_args()
    if min(*args.size, args.samples, args.preview if args.preview is not None else 1) < 1:
        p.error("All sizes and sample counts must be positive")
    if args.profile < 0:
        p.error("--profile must be nonnegative")
    if args.profile and not args.preview:
        args.preview = 256
    n = args.preview or args.size[0]
    app = f.Testbed(width=n, height=n, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE, build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    configure_camera(app.scene.camera)
    for size in args.size:
        n = args.preview or size
        app.resize_frame_buffer(n, n)
        times = {}
        for variant in args.variant:
            modes = [None, args.macro_steps] if args.renderer == "both" else [
                args.macro_steps if args.renderer == "macrofacet" else None]
            for steps in modes:
                result = render(app, OUT/str(size), variant, n, args.samples, args.preview, steps, args.profile)
                if result:
                    key, times_for_key = result
                    times[key] = times_for_key
        if times:
            summary = dict(width=n, frames=args.profile, frames_ms=times,
                           median_ms={key: float(np.median(v)) for key, v in times.items()})
            (OUT/str(size)/"timings.json").write_text(json.dumps(summary, indent=2))


def open_scene(m, macro_steps=None):
    name = "CheckerboardsMacrofacet" if macro_steps else "CheckerboardsGPIS"
    graph = make_renderer(f.RenderGraph(name), OUT/"64/refined.vdb", macro_steps)
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE))
    configure_camera(m.scene.camera)


if "m" in globals():
    open_scene(m)
elif __name__ == "__main__":
    main()
