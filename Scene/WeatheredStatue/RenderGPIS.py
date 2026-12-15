"""Open in Mogwai after baking, or render all three constant materials headlessly."""

import argparse
import json
from pathlib import Path
from runpy import run_path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from MeshReference import BUILD, VIEWS, MATERIALS, f
import numpy as np

ROOT = BUILD / "WeatheredStatue"
METHODS = ("mean", "macro", "lattice")
# Linear RGB (achromatic), perceptual roughness, metallic.
PRESETS = {"Lambert": (.4, .5, 0.), "Glossy": (.4, .30, 0.), "Metal": (.7, .20, 1.)}
make_graph = run_path(str(BUILD.parent / "scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]


def material_options(method, material):
    color, roughness, metallic = PRESETS[material]
    mode = "lambert" if material == "Lambert" else "ggxFixed"
    opts = dict(sdfFixedAlbedo=f.float3(color, color, color), sdfRoughness=roughness,
                sdfMetallic=metallic, sdfFrostbiteDiffuse=True)
    opts["phase" if method == "macro" else "sdfBSDF"] = mode
    return opts


def renderer(graph, method, material, fine, grid, seed=20261024):
    asset = ROOT / "fields" / f"statue-{fine}-{grid}.vdb"
    if not asset.is_file():
        raise FileNotFoundError(f"Run Experiment.py --stage bake --fine {fine} --grid {grid} first.")
    if method == "macro":
        options = dict(renderer="MacrofacetGPISPass", tracking="integral", tabulatedOctree=False,
                       vdbStepsPerCell=16, maxBounces=20)
    else:
        options = dict(gridName="sdf", sdfLOD="meanOnly" if method == "mean" else "filtered",
                       sdfMaterialMode="mean", latticeSpacingInEll=.5)
    return make_graph(
        graph=graph, sdfFile=str(asset), seed=seed, **options, **material_options(method, material),
        sdfSunEnabled=True, sdfSunDirection=f.float3(-.89, .56, .55),
        sdfSunIrradiance=f.float3(5., 4.75, 4.5), sdfSunSkyScale=1., sdfUseSceneEnvMap=True,
        sdfGroundEnabled=False, useRussianRoulette=True, russianRouletteStartBounce=3,
    )


def set_view(camera, view):
    position, target, focal = VIEWS[view]
    camera.position, camera.target = f.float3(*position), f.float3(*target)
    camera.up = f.float3(0., 1., 0.)
    camera.aspectRatio, camera.frameHeight, camera.focalLength = 1., 24., focal
    return position, target, focal


def capture(app, graph, method, material, view, grid, args):
    folder = args.out / view / material
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{method}-{grid}"
    position, target, focal = set_view(app.scene.camera, view)
    # Preserve the original full/close frame sequence when rendering one view alone.
    # set_properties resets the GPIS frame index, while Accumulate.reset() only
    # clears radiance. The first frame below warms up the new camera.
    view_seed = (args.seed + tuple(VIEWS).index(view) * (args.samples + 1)) & 0xffffffff
    graph.get_pass("GPIS").set_properties(dict(seed=view_seed))
    app.frame()
    graph.get_pass("Accumulate").reset()
    start = perf_counter()
    for _ in range(args.samples):
        app.frame()
    rgba = graph.get_output("Accumulate.output").to_numpy().reshape(args.size, args.size, 4)
    rgb = rgba[..., :3].copy()
    if not np.isfinite(rgb).all() or not rgb.std():
        raise RuntimeError(f"Invalid {name} in {folder}")
    np.save(folder / (name+".npy"), rgb)
    color, roughness, metallic = PRESETS[material]
    meta = dict(view=view, material=material, method=method, grid=grid, fine=args.fine,
                size=args.size, spp=args.samples, seed=args.seed, first_sample_seed=(view_seed+1) & 0xffffffff,
                position=position,
                target=target, focal_length=focal, frame_height=24., base_color=color,
                roughness=None if material == "Lambert" else roughness, metallic=metallic,
                mean_rgb=rgb.mean((0, 1), dtype=np.float64).tolist())
    (folder / (name+".json")).write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
    print(view, material, name, args.samples, "spp", f"{perf_counter()-start:.2f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "experiment")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--fine", type=int, default=256)
    p.add_argument("--grid", type=int, nargs="+", default=[64, 128])
    p.add_argument("--seed", type=int, default=20261024)
    p.add_argument("--view", nargs="+", choices=VIEWS, default=list(VIEWS))
    p.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--material", nargs="+", choices=MATERIALS, default=MATERIALS)
    args = p.parse_args()
    if args.size < 8 or args.samples < 1:
        p.error("Require size >= 8 and samples >= 1.")
    app = f.Testbed(width=args.size, height=args.size, create_window=False,
                    device=f.Device(type=f.DeviceType.D3D12))
    # Only the camera and the environment are read by either GPIS pass.
    app.load_scene(HERE / "Lambert.pyscene", build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    for grid in args.grid:
        for method in args.method:
            print(f"Loading {method} {args.fine} -> {grid}", flush=True)
            graph = renderer(app.create_render_graph(f"Statue-{method}-{grid}"), method,
                             args.material[0], args.fine, grid, args.seed)
            graph.mark_output("Accumulate.output")
            app.render_graph = graph
            for i, material in enumerate(args.material):
                if i:
                    graph.get_pass("GPIS").set_properties(material_options(method, material))
                for view in args.view:
                    capture(app, graph, method, material, view, grid, args)


def statue(method="lattice", material="Glossy", grid=128, view="full", fine=256):
    """Mogwai console example: statue("macro", "Metal", 64, "close")."""
    if method not in METHODS or material not in PRESETS or view not in VIEWS:
        raise ValueError(f"Expected method in {METHODS}, material in {MATERIALS}, view in {tuple(VIEWS)}")
    graph = renderer(f.RenderGraph("WeatheredStatue"), method, material, fine, grid)
    m.addGraph(graph)
    m.setActiveGraph(graph)
    set_view(m.scene.camera, view)


if "m" in globals():
    m.loadScene(str(HERE / "Glossy.pyscene"))
    statue()
elif __name__ == "__main__":
    main()
