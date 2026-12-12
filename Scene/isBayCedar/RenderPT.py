"""Render the Bay Cedar with Falcor's built-in PathTracer on D3D12."""
import argparse
import json
from pathlib import Path
import struct
from time import perf_counter
import zlib

import falcor as f
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "build" / "isBayCedar"


def write_png(path, image):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    h, w, _ = image.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\x00" + row[:, :3].tobytes() for row in image)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def path_tracer(graph):
    graph.create_pass("Visibility", "VBufferRT", {"samplePattern": "Stratified", "sampleCount": 64})
    graph.create_pass("PT", "PathTracer", {"samplesPerPixel": 1, "maxSurfaceBounces": 12,
                                           "useRussianRoulette": True})
    graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.create_pass("Filmic", "ToneMapper", {"operator": "HejiHableAlu", "autoExposure": False,
                                               "useSceneMetadata": False, "outputFormat": "RGBA8UnormSrgb"})
    graph.add_edge("Visibility.vbuffer", "PT.vbuffer")
    graph.add_edge("Visibility.viewW", "PT.viewW")
    graph.add_edge("PT.color", "Accumulate.input")
    graph.add_edge("Accumulate.output", "Filmic.src")
    graph.mark_output("Filmic.dst")
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--output", type=Path, default=OUTPUT / "cedar-pt.png")
    parser.add_argument("--detail", action="store_true", help="Render a second view of the upper branches.")
    args = parser.parse_args()
    if min(args.width, args.height, args.samples) < 1:
        parser.error("Width, height and sample count must be positive.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=device)
    graph = path_tracer(app.create_render_graph("CedarPT"))
    graph.mark_output("Accumulate.output")
    app.render_graph = graph
    start = perf_counter()
    app.load_scene(HERE / "isBayCedar.pyscene", build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    app.scene.camera.aspectRatio = args.width / args.height
    expected = json.loads((HERE / "geometry/model.json").read_text(encoding="utf8"))["triangles"]
    count = app.scene.stats["instancedTriangleCount"]
    if count != expected + 2:
        raise RuntimeError(f"Expected {expected} tree triangles and two ground triangles, loaded {count}")
    print(f"Scene ready in {perf_counter()-start:.2f}s, {count:,} triangles including ground", flush=True)
    render_view(app, graph, args, args.output)
    if args.detail:
        # Camera changes reset AccumulatePass before the first close-up sample.
        app.scene.camera.target = f.float3(-33.0, 30.6, 8.0)
        app.scene.camera.focalLength = 161.0
        render_view(app, graph, args, args.output.with_name(args.output.stem + "-detail.png"))


def render_view(app, graph, args, output):
    start = perf_counter()
    for sample in range(1, args.samples+1):
        app.frame()
        if sample in (1, 8, 32, args.samples) or sample % 128 == 0:
            shape = (args.height, args.width, 4)
            rgb = graph.get_output("Accumulate.output").to_numpy().reshape(shape)[...,:3]
            if not np.isfinite(rgb).all() or rgb.std() == 0 or rgb.max() <= 0:
                raise RuntimeError("Unexpected path-traced radiance")
            png = graph.get_output("Filmic.dst").to_numpy().reshape(shape)
            if png.dtype != np.uint8:
                raise RuntimeError("Expected an 8-bit filmic output")
            write_png(output, png)
            print(f"{sample} spp, {perf_counter()-start:.2f}s, mean RGB {rgb.mean(axis=(0,1))}", flush=True)
    np.save(output.with_suffix(".npy"), rgb)
    print(output)


if "m" in globals():
    graph = path_tracer(f.RenderGraph("CedarPT"))
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(HERE / "isBayCedar.pyscene"), buildFlags=f.SceneBuilderFlags.RTDontMergeStatic)
elif __name__ == "__main__":
    main()
