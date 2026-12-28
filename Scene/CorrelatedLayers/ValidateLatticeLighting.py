"""Compare direct-light estimators at identical frame seeds on Dragon.

    python -B Scene/CorrelatedLayers/ValidateLatticeLighting.py --width 128 --spp 64
    python -B Scene/CorrelatedLayers/ValidateLatticeLighting.py --renderers lattice --modes bsdf mis
    python -B Scene/CorrelatedLayers/ValidateLatticeLighting.py --renderers fcc recache --modes bsdf nee mis cosine --env-only
    python -B Scene/CorrelatedLayers/ValidateLatticeLighting.py --quad --lambert --spp 128

The directional delta remains explicit in every mode. Compare estimators within
each renderer because the geometry realizations and path depth policies differ.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from Fields import ROOT, SEED, falcor
from Render import display, png
from ValidateOctree import SCENES


# useNEE, useMIS, importanceSampleEnv
MODES = {"bsdf": (False, False, True), "nee": (True, False, True),
         "mis": (True, True, True), "cosine": (True, True, False)}
Y = np.array([.2126, .7152, .0722])


def capture(app, graph, gp, args, mode, path):
    nee, mis, importance = MODES[mode]
    settings = dict(seed=args.seed, useNEE=nee, useMIS=mis, importanceSampleEnv=importance)
    gp.set_properties(dict(seed=args.seed ^ 1))
    gp.set_properties(settings)
    props = gp.properties
    for key, value in settings.items():
        if props.get(key) != value:
            raise RuntimeError(f"Expected {key}={value}, got {props.get(key)}")

    # Welford updates on raw frames. Treat a whole frame as a single sample
    # when computing uncertainty in the image mean, including shared fields.
    mean_rgb = np.zeros((args.height, args.width, 3))
    m2 = np.zeros(mean_rgb.shape[:2])
    frames = np.empty(args.spp)
    for i in range(args.spp):
        app.frame()
        pixels = graph.get_output("GPIS.color").to_numpy().reshape(args.height, args.width, 4)
        if not np.isfinite(pixels).all():
            raise RuntimeError(f"Non-finite sample {i} in {path.name}")
        rgb = pixels[..., :3]
        frames[i] = rgb.mean(axis=(0, 1), dtype=float) @ Y
        delta = rgb - mean_rgb
        mean_rgb += delta / (i + 1)
        m2 += (delta @ Y) ** 2 * (i / (i + 1))
    if frames.mean() <= 0:
        raise RuntimeError(f"No lighting in {path.name}")
    variance = m2 / (args.spp - 1)
    png(display(mean_rgb), path.with_suffix(".png"))
    np.savez_compressed(path.with_suffix(".npz"), rgb=mean_rgb, variance_y=variance)
    return dict(settings=settings, mean_y=float(frames.mean()), se_y=float(frames.std(ddof=1) / np.sqrt(args.spp)),
                mean_pixel_variance_y=float(variance.mean()), frame_means_y=frames.tolist())


def run(args):
    aspect, sun, light, ground, extent = SCENES["DragonGPIS"]
    if args.env_only or args.quad:
        light = (0., 0., 0.)
    args.height = max(1, round(args.width / aspect))
    folder = ROOT / "Scene" / "DragonGPIS"
    f = falcor()
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / "DragonGPIS.pyscene")
    if app.scene.envMap is None:
        raise RuntimeError("Dragon's HDR environment is missing")
    app.scene.camera.aspectRatio = args.width / args.height
    common = dict(sdfFile=str(folder / "DragonGPIS.gpis"), sdfBSDF="lambert" if args.lambert else "ggx", seed=args.seed,
                  sdfUseSceneEnvMap=not args.quad, sdfSkyLighting=not args.quad, sdfSunSkyScale=1.,
                  sdfSunEnabled=not (args.env_only or args.quad),
                  sdfSunDirection=f.float3(*sun), sdfSunIrradiance=f.float3(*light),
                  sdfGroundEnabled=True, sdfGroundAlbedo=f.float3(*ground), sdfGroundHalfExtent=extent)
    lighting = "quad" if args.quad else ("env" if args.env_only else "sun-env")
    suffix = ("-lambert" if args.lambert else "") + ("-wave" if args.wavefront else "")
    out = args.out / f"Dragon-{args.width}-{args.spp}spp-{args.seed}-{lighting}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scene="DragonGPIS", width=args.width, height=args.height, spp=args.spp, seed=args.seed,
                  env_only=args.env_only, lighting=lighting, bsdf=common["sdfBSDF"], wavefront=args.wavefront,
                  gpu=app.device.info.adapter_name, reference=args.modes[0], results={})
    for renderer in args.renderers:
        graph = app.create_render_graph("Lighting_" + renderer)
        if renderer == "lattice":
            plugin = "LatticeGPISPass"
            opts = dict(latticePairCapacity=64, latticeSpacingInEll=.5, kernelRadiusInEll=3.,
                        tabulatedOctree=True, tabulatedOctreeSigma=3., useRussianRoulette=True, russianRouletteStartBounce=3)
        else:
            plugin = "ReCacheGPISPass"
            opts = dict(fccMode="cached" if renderer == "fcc" else "off", fccSparse=renderer == "fcc",
                        fccTileSize=8, kappa=2., band=3., maxScatters=2, freezeRealization=False,
                        fccWavefront=args.wavefront and renderer == "fcc")
            # Lattice uses the built-in tilted shaderball emitter. ReCache
            # and FCC use the horizontal Dragon square. Compare within rows.
            if args.quad:
                opts["quadSize"] = 1.
        gp = graph.create_pass("GPIS", plugin, dict(**common, **opts))
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        rows = report["results"][renderer] = {}
        for mode in args.modes:
            print(renderer, mode, flush=True)
            row = rows[mode] = capture(app, graph, gp, args, mode, out / f"{renderer}-{mode}")
            ref = rows[args.modes[0]]
            delta = np.asarray(row["frame_means_y"]) - ref["frame_means_y"]
            row.update(delta_y=float(delta.mean()), delta_se=float(delta.std(ddof=1) / np.sqrt(args.spp)))
            if ref["mean_pixel_variance_y"] > 0:
                row["variance_ratio"] = row["mean_pixel_variance_y"] / ref["mean_pixel_variance_y"]
            print({k: v for k, v in row.items() if isinstance(v, float)}, flush=True)
        del gp, graph
    path = out / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--renderers", nargs="+", choices=("lattice", "fcc", "recache"), default=["lattice", "fcc"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["bsdf", "nee", "mis"], help="First mode is reference")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    lights = parser.add_mutually_exclusive_group()
    lights.add_argument("--env-only", action="store_true", help="Disable the directional light")
    lights.add_argument("--quad", action="store_true", help="Use each renderer's native area-light preset")
    parser.add_argument("--lambert", action="store_true", help="Use diffuse scattering instead of GGX")
    parser.add_argument("--wavefront", action="store_true", help="Enable path queues for FCC only")
    parser.add_argument("--out", type=Path, default=ROOT / "build/LatticeLighting")
    args = parser.parse_args()
    if args.width < 1 or args.spp < 2 or not 0 <= args.seed <= 0xffffffff:
        parser.error("Expected positive width, at least two samples and a uint32 seed")
    run(args)
