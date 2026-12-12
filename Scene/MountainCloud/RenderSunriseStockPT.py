"""Terrain-only control rendered by Falcor's stock PathTracer on D3D12.

Run after preparing SunriseTerrain.obj. The environment approximates the
indirect sky in SunriseLighting.slang and is also visible to camera rays.
This control omits VDB scattering, the camera-only sun disk and distance haze.
The stock pass uses the imported OBJ material and its own pixel sampling.
"""
import argparse
from pathlib import Path
from time import perf_counter

import falcor as f
import numpy as np

from RenderSunrise import ASSETS, SCENE, write_png


OUTPUT = ASSETS / "phase"


def write_sky():
    # Lat-long direction convention from MathHelpers.slang. Do not include
    # the disk here, as direct sunlight is sampled using a directional light.
    w, h = 512, 256
    phi = ((np.arange(w) + .5) * (2. / w) - 1.) * np.pi
    theta = (np.arange(h)[:, None] + .5) * (np.pi / h)
    x, y, z = np.sin(theta) * np.sin(phi), np.cos(theta), -np.sin(theta) * np.cos(phi)
    sun = np.array([.158, .141, -1.])
    sun /= np.linalg.norm(sun)
    r = np.sqrt((x - sun[0])**2 + (y - sun[1])**2 + (z - sun[2])**2)
    t = (.5 + .5 * y)[..., None]
    indirect = (1. - t) * np.array([.065, .044, .105]) + t * np.array([.37, .54, .88])
    sky = .38 * indirect + .21 * np.exp(-8. * r[..., None]) * np.array([12., 5.4, 2.])

    # Flat Radiance RGBE. This positive sky has no black pixels or RLE markers.
    exponent = np.frexp(sky.max(axis=-1))[1]
    rgbe = np.empty((h, w, 4), dtype=np.uint8)
    rgbe[..., :3] = np.ldexp(sky, 8 - exponent[..., None])
    rgbe[..., 3] = 128 + exponent
    with (OUTPUT / "stock-sky.hdr").open("wb") as stream:
        stream.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode("ascii"))
        stream.write(rgbe.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()
    if min(args.width, args.height, args.samples) < 1:
        parser.error("Image dimensions and sample count must be positive.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_sky()
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=device)
    graph = app.create_render_graph("SunriseStockPT")
    graph.create_pass("Visibility", "VBufferRT", {"samplePattern": "Stratified", "sampleCount": 16})
    graph.create_pass("PT", "PathTracer", {"samplesPerPixel": 1, "maxSurfaceBounces": 20,
                                            "useRussianRoulette": True})
    graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.create_pass("Filmic", "ToneMapper", {
        "operator": "HejiHableAlu", "autoExposure": False, "useSceneMetadata": False,
        "outputFormat": "RGBA8UnormSrgb",
    })
    graph.add_edge("Visibility.vbuffer", "PT.vbuffer")
    graph.add_edge("Visibility.viewW", "PT.viewW")
    graph.add_edge("PT.color", "Accumulate.input")
    graph.add_edge("Accumulate.output", "Filmic.src")
    graph.mark_output("Accumulate.output")
    graph.mark_output("Filmic.dst")
    app.render_graph = graph
    app.load_scene(SCENE / "SunriseStockPT.pyscene")
    app.scene.camera.aspectRatio = args.width / args.height
    start = perf_counter()
    for _ in range(args.samples):
        app.frame()
    shape = args.height, args.width, 4
    rgb = graph.get_output("Accumulate.output").to_numpy().reshape(shape)[..., :3]
    if not np.isfinite(rgb).all() or rgb.max() <= 0 or rgb.std() <= 0:
        raise RuntimeError("Unexpected PathTracer output. Check the render log.")
    pixels = graph.get_output("Filmic.dst").to_numpy().reshape(shape)
    np.save(OUTPUT / "stock.npy", rgb)
    write_png(OUTPUT / "stock.png", pixels)
    print(f"Stock PathTracer terrain only, {args.width}x{args.height}, {args.samples} spp, "
          f"{perf_counter()-start:.2f}s, mean RGB {rgb.mean(axis=(0, 1))}")


if __name__ == "__main__":
    main()
