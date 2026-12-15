"""Matched Shaderball renders on Falcor D3D12. Run Bake.py first, then Render.py."""
from pathlib import Path
import argparse
import json
import math
from runpy import run_path
import time

import numpy as np
import falcor as f

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/GPIS-Talk/Shaderball-Falcor"
SEED = 20261024
PASSES = {"macrofacet": "MacrofacetGPISPass", "lattice": "LatticeGPISPass"}
write_png = run_path(str(ROOT / "Scene/MountainCloud/RenderSunrise.py"))["write_png"]


def render(mode, size, spp, tracking):
    field = (OUT / "Shaderball.gpis").resolve(strict=True)
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=size, height=size, create_window=False, device=device)
    graph = app.create_render_graph("Shaderball")
    settings = dict(sdfFile=str(field), seed=SEED, shaderballReference=True,
                    tabulatedOctree=True, tabulatedOctreeSigma=3.,
                    sdfGroundEnabled=True, sdfGroundHalfExtent=15.,
                    useRussianRoulette=True, russianRouletteStartBounce=3)
    if mode == "lattice":
        settings.update(latticeMode=0, latticeSpacingInEll=.5, kernelRadiusInEll=3., latticePairCapacity=16)
    else:
        settings.update(phase="conductor", tracking=tracking, maxBounces=20)
    gp = graph.create_pass("GPIS", PASSES[mode], dict(**settings, sdfGroundAlbedo=f.float3(1.,1.,1.)))
    props = gp.properties
    for key, value in settings.items():
        if str(props[key]) != str(value) and props[key] != value:
            raise RuntimeError(f"Unexpected {key}: {props[key]}, expected {value}")
    graph.create_pass("Mean", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("GPIS.color", "Mean.input")
    graph.create_pass("Filmic", "ToneMapper", {"operator": "HejiHableAlu", "autoExposure": False,
                      "useSceneMetadata": False, "outputFormat": "RGBA8UnormSrgb"})
    graph.add_edge("Mean.output", "Filmic.src")
    graph.mark_output("Mean.output")
    graph.mark_output("Filmic.dst")
    app.render_graph = graph
    app.load_scene(Path(__file__).with_name("Shaderball.pyscene"))
    app.scene.camera.aspectRatio = 1.
    app.scene.camera.frameHeight = 36.
    app.scene.camera.focalLength = 18. / math.tan(math.radians(10.))
    print(PASSES[mode], settings, flush=True)
    t0 = time.perf_counter()
    for k in range(1, spp + 1):
        app.frame()
        if k not in (1, 16, 64, 128, 256, 512, 1024, spp):
            continue
        rgb = graph.get_output("Mean.output").to_numpy().reshape(size, size, 4)[..., :3].copy()
        if not np.isfinite(rgb).all() or rgb.max() <= 0. or rgb.min() < 0.:
            raise RuntimeError("Invalid linear HDR render")
        display = graph.get_output("Filmic.dst").to_numpy().reshape(size, size, 4)
        folder = OUT / f"{size}px-{k}spp"
        folder.mkdir(exist_ok=True)
        tag = mode + ("-integral" if mode == "macrofacet" and tracking == "integral" else "")
        write_png(folder / (tag + ".png"), display)
        np.save(folder / (tag + ".npy"), rgb)
        meta = dict(renderer="Falcor D3D12", renderPass=PASSES[mode], properties=settings, spp=k,
                    groundAlbedo=[1,1,1], resolution=[size,size], amplitude=.08, lengthScale=.4,
                    meanRGB=rgb.mean(axis=(0,1), dtype=np.float64).tolist(), tonemapper="HejiHableAlu")
        (folder / (tag + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf8")
        print(tag, k, meta["meanRGB"], round(time.perf_counter()-t0, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(PASSES)+("both",), default="both")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--spp", type=int, default=128)
    parser.add_argument("--tracking", choices=("delta","integral"), default="delta")
    args = parser.parse_args()
    if min(args.spp, args.size) <= 0:
        parser.error("Use positive size and spp.")
    for mode in PASSES if args.mode == "both" else (args.mode,):
        render(mode, args.size, args.spp, args.tracking)
