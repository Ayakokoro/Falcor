"""Open in Mogwai at 16:9 or run with Python for a headless D3D12 render."""

from pathlib import Path
from runpy import run_path

import falcor as f

SCENE = Path(__file__).resolve().parent
ROOT = SCENE.parents[1]
ASSETS = ROOT / "build/sunrise"
MESH = ASSETS / "SunriseTerrain.obj"
CLOUD = ASSETS / "SunriseClouds.vdb"


def sunrise_graph(mesh=MESH, cloud=CLOUD, resolution=129, levels=3, budget=2.0, extinction=13.0, graph=None,
                  random_phase=False, reference=False, seed=20261024, coarse_pt=False, density_first=False, band=3.0,
                  refine_roots=False, opacity_only=False, denoise="off", denoise_options=None, node_sigma=0.0,
                  stationary_lut=False):
    if stationary_lut and (reference or coarse_pt):
        raise ValueError("The stationary cloud LUT requires GPIS.")
    make_graph = run_path(str(ROOT / "scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    settings = dict(
        denoise=denoise, denoise_options=denoise_options,
        seed=seed,
        meshFile=str(mesh.resolve(strict=True)),
        clipmapResolution=resolution, amplitude=0.0025,
        cloudDensityFile=str(cloud.resolve(strict=True)),
        cloudDensityGrid="density",
        cloudExtinctionScale=extinction,
        cloudColor=f.float3(0.94, 0.955, 0.995),
        russianRouletteStartBounce=3,
        sdfSunDirection=f.float3(0.158, 0.141, -1.0),
        sdfSunIrradiance=f.float3(12.0, 5.4, 2.0), sdfSunSkyScale=0.38,
    )
    if opacity_only:
        if coarse_pt or reference:
            settings["cloudOpacityOnly"] = True
        else:
            settings.update(surfaceEnabled=False, sdfPrimaryDistance=True, cloudColor=f.float3(1.0, 1.0, 1.0))
    if coarse_pt:
        return make_graph(graph=graph, renderer="SunrisePathTracer", cloudDensityClipmap=True, clipmapLevels=levels, **settings)
    if reference:
        return make_graph(graph=graph, renderer="SunrisePathTracer", **settings)
    if density_first:
        settings["densityFirst"] = True
        if refine_roots:
            settings["refineDensityRoots"] = True
    return make_graph(
        graph=graph, **settings, kernelMode="spatial", randomLatticePhase=random_phase, latticeNodeSigma=node_sigma,
        clipmapLevels=levels, clipmapUpdateBudgetMs=budget, fieldBlendWidth=0.035, fieldBandSigma=0.0 if density_first else band,
        correlationLength=0.04, cloudEnabled=extinction > 0, cloudAmplitude=0.085, cloudCorrelationLength=0.052,
        cloudStationaryLUT=stationary_lut, useRussianRoulette=True, sdfSunEnabled=True, sunriseSky=True,
    )


def write_png(path, pixels):
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    height, width = pixels.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\0" + row[:, :3].tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))


def render():
    import argparse
    import time
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--denoise", choices=("off", "plain", "guided"), default="off",
                        help="Filter GPIS radiance before tone mapping. With --linear also save the unfiltered .raw.npy.")
    parser.add_argument("--resolution", type=int, default=129)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--extinction", type=float, default=13.0, help="Use zero for a terrain-only control.")
    parser.add_argument("--mesh", type=Path, default=MESH)
    parser.add_argument("--cloud", type=Path, default=CLOUD)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reference", action="store_true", help="Path trace original triangles and the native VDB.")
    modes.add_argument("--coarse-pt", action="store_true", help="Path trace the triangles with the GPIS clipmap density.")
    modes.add_argument("--density-first", action="store_true", help="Interpolate density before decoding GPIS parameters.")
    parser.add_argument("--stationary-lut", action="store_true",
                        help="Use the stationary first-passage fit for the GPIS cloud mean.")
    parser.add_argument("--refine-roots", action="store_true", help="With --density-first, check and refine inconsistent cubic roots.")
    parser.add_argument("--band", type=float, default=3.0, help="GPIS octree band. Use zero for matched interpolation tests.")
    parser.add_argument("--node-sigma", type=float, default=0., help="Cross-cell GPIS increment margin. Try 6, or 0 to disable.")
    modes.add_argument("--random-phase", action="store_true", help="Shift the 1D GPIS lattice once per ray flight.")
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--half", action="store_true", help="Save the first half's linear average for paired error estimates.")
    parser.add_argument("--linear", action="store_true", help="Also save linear RGB as a NumPy array.")
    args = parser.parse_args()
    if args.stationary_lut and (args.reference or args.coarse_pt):
        parser.error("--stationary-lut requires GPIS.")
    if not 0 <= args.node_sigma < float("inf"):
        parser.error("--node-sigma must be finite and nonnegative.")
    if args.node_sigma and (args.reference or args.coarse_pt or args.density_first or args.band <= 0):
        parser.error("--node-sigma needs the GPIS clipmap with a positive --band and precomputed GP parameters.")
    if args.denoise != "off" and (args.reference or args.coarse_pt):
        parser.error("--denoise requires the GPIS renderer. The path tracer has no GPIS guide outputs.")
    if args.refine_roots and not args.density_first:
        parser.error("--refine-roots requires --density-first.")
    if args.half and args.samples % 2:
        parser.error("--half requires an even sample count.")
    if args.output is None:
        name = "reference" if args.reference else "random-phase" if args.random_phase else "sunrise"
        if args.coarse_pt or args.density_first:
            name = "coarse-pt" if args.coarse_pt else "density-first"
        if args.refine_roots:
            name += "-refined"
        if args.stationary_lut:
            name += "-stationary-lut"
        if args.node_sigma:
            name += f"-node{args.node_sigma:g}"
        if args.denoise != "off":
            name += f"-denoise-{args.denoise}"
        args.output = ASSETS / (name + ".png")
    if min(args.width, args.height, args.samples) < 1 or not 0 <= args.extinction < float("inf"):
        parser.error("Expected positive image dimensions and samples, and nonnegative finite extinction.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=device)
    # A zero CPU budget completes all clipmap levels before the first sample.
    graph = sunrise_graph(args.mesh, args.cloud, args.resolution, args.levels, 0.0, args.extinction,
                          graph=app.create_render_graph("Sunrise"), random_phase=args.random_phase,
                          reference=args.reference, seed=args.seed, coarse_pt=args.coarse_pt,
                          density_first=args.density_first, band=args.band, refine_roots=args.refine_roots,
                          denoise=args.denoise, node_sigma=args.node_sigma, stationary_lut=args.stationary_lut)
    hdr_output = "Accumulate.output" if args.denoise == "off" else "Denoise.output"
    graph.mark_output(hdr_output)
    if args.denoise != "off" and (args.linear or args.half):
        graph.mark_output("Denoise.raw")
    app.render_graph = graph
    app.load_scene(SCENE / "Sunrise.pyscene")
    app.scene.camera.aspectRatio = args.width / args.height
    start = time.perf_counter()
    for index in range(1, args.samples + 1):
        app.frame()
        halfway = args.half and index == args.samples // 2
        if index in (1, 8, 32, args.samples) or index % 128 == 0 or halfway:
            rgb = graph.get_output(hdr_output).to_numpy().reshape(args.height, args.width, 4)[:, :, :3]
            if not np.isfinite(rgb).all() or rgb.max() <= 0:
                raise RuntimeError("Unexpected GPIS radiance. Check the render log.")
            pixels = graph.get_output("Filmic.dst").to_numpy()
            if pixels.dtype != np.uint8:
                raise RuntimeError("Expected an 8-bit sRGB output.")
            write_png(args.output, pixels.reshape(args.height, args.width, 4))
            if halfway:
                np.save(args.output.with_suffix(".half.npy"), rgb)
            if args.denoise != "off" and (halfway or (args.linear and index == args.samples)):
                raw = graph.get_output("Denoise.raw").to_numpy().reshape(args.height, args.width, 4)[:, :, :3]
                if not np.isfinite(raw).all():
                    raise RuntimeError("Non-finite raw GPIS radiance.")
                np.save(args.output.with_suffix(".half.raw.npy" if halfway else ".raw.npy"), raw)
            print(f"{index} spp, {time.perf_counter()-start:.2f}s, mean RGB {rgb.mean(axis=(0, 1))}", flush=True)
    if args.linear:
        np.save(args.output.with_suffix(".npy"), rgb)
    print(args.output)


if "m" in globals():
    import os
    graph = sunrise_graph(denoise=os.getenv("FALCOR_GPIS_DENOISE", "off"))
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE / "Sunrise.pyscene"))
elif __name__ == "__main__":
    render()
