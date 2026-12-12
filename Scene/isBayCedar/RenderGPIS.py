"""Render the baked Bay Cedar GPIS in Mogwai or headlessly with Falcor.

The default view matches RenderPT.py. Use --detail for a second close-up.
With --primary the linear RGB array is first-hit albedo weighted by coverage.
The corresponding .coverage.npy stores the untonemapped hit fraction.
"""
import argparse
from pathlib import Path
from runpy import run_path

import falcor as f
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "build" / "isBayCedar"
ASSET = OUTPUT / "cedar-385.vdb"
CAMERA = HERE / "CedarCamera.pyscene"
make_graph = run_path(str(ROOT / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]


def cedar_graph(graph, asset=ASSET, mean_only=False, primary=False):
    return make_graph(
        graph=graph, sdfFile=str(asset.resolve(strict=True)), gridName="sdf",
        sdfLOD="meanOnly" if mean_only else "filtered", sdfMaterialMode="mean",
        sdfPrimaryAlbedo=primary, sdfGroundEnabled=not primary,
        sdfGroundAlbedo=f.float3(0.33, 0.305, 0.255), sdfGroundHalfExtent=600.0,
        # The PT light stores the propagation direction. GPIS expects the direction to the sun.
        sdfSunEnabled=True, sdfSunDirection=f.float3(-0.69, 0.68, 0.25),
        sdfSunIrradiance=f.float3(4.6, 4.05, 3.15), sdfSunSkyScale=1.0,
        sdfUseSceneEnvMap=True, useRussianRoulette=True, russianRouletteStartBounce=3,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=ASSET)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--output", type=Path, help="PNG path, default build/isBayCedar/cedar-gpis.png.")
    parser.add_argument("--detail", action="store_true", help="Also render the PT close-up camera.")
    parser.add_argument("--mean-only", action="store_true", help="Disable the random residual at the same resolution.")
    parser.add_argument("--primary", action="store_true", help="Capture first-hit albedo and coverage without ground or lighting.")
    args = parser.parse_args()
    if min(args.width, args.height, args.samples) < 1:
        parser.error("Width, height and sample count must be positive.")
    if args.output is None:
        suffix = ("-mean-only" if args.mean_only else "") + ("-primary" if args.primary else "")
        args.output = OUTPUT / f"cedar-gpis{suffix}.png"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    helpers = run_path(str(HERE / "RenderPT.py"))
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=device)
    graph = cedar_graph(app.create_render_graph("CedarGPIS"), args.asset, args.mean_only, args.primary)
    graph.mark_output("Accumulate.output")
    app.render_graph = graph
    app.load_scene(CAMERA)
    app.scene.camera.aspectRatio = args.width / args.height

    def capture(output):
        helpers["render_view"](app, graph, args, output)
        if args.primary:
            rgba = graph.get_output("Accumulate.output").to_numpy().reshape(args.height, args.width, 4)
            coverage = rgba[..., 3]
            if not np.isfinite(coverage).all() or np.min(coverage) < 0 or np.max(coverage) > 1:
                raise RuntimeError("Invalid first-hit coverage")
            np.save(output.with_suffix(".coverage.npy"), coverage)
            mask = np.rint(coverage * 255).astype(np.uint8)
            helpers["write_png"](output.with_suffix(".coverage.png"), np.repeat(mask[..., None], 3, axis=2))
            print(f"Mean hit coverage {coverage.mean():.6f}", flush=True)

    capture(args.output)
    if args.detail:
        app.scene.camera.target = f.float3(-33.0, 30.6, 8.0)
        app.scene.camera.focalLength = 161.0
        capture(args.output.with_name(args.output.stem + "-detail.png"))


if "m" in globals():
    graph = cedar_graph(f.RenderGraph("CedarGPIS"))
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(CAMERA))
elif __name__ == "__main__":
    main()
