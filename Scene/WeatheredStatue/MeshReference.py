"""Render tent-filtered mesh references for the WeatheredStatue experiment."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build"
RELEASE = BUILD / "windows-vs2022/bin/Release"
if (RELEASE / "python/falcor").is_dir():
    os.environ["PATH"] = str(RELEASE) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(RELEASE / "python"))

import falcor as f


VIEWS = {
    "full": ((1.30, 1.27, 3.4), (0., .94, 0.), 36.),
    "close": ((.58, 1.83, 1.52), (0., 1.62, .02), 40.),
}
MATERIALS = ("Lambert", "Glossy", "Metal")


def path_tracer(graph, samples, bounces):
    graph.create_pass("Visibility", "GBufferRT", dict(samplePattern="Stratified", sampleCount=min(samples, 1024)))
    graph.create_pass("PT", "PathTracer", dict(samplesPerPixel=1, maxSurfaceBounces=bounces,
                                               useRussianRoulette=True))
    graph.add_edge("Visibility.vbuffer", "PT.vbuffer")
    graph.add_edge("Visibility.viewW", "PT.viewW")
    graph.mark_output("PT.color")
    graph.mark_output("Visibility.posW")
    return graph


def render(app, graph, view, material, args):
    n = args.size
    w = n + 2
    folder = args.out / view / material
    folder.mkdir(parents=True, exist_ok=True)
    position, target, focal = VIEWS[view]
    camera = app.scene.camera
    camera.position, camera.target = f.float3(*position), f.float3(*target)
    camera.up = f.float3(0., 1., 0.)
    camera.aspectRatio, camera.focalLength = 1., focal
    # A one-pixel border supplies all neighbors needed by the GPIS tent.
    camera.frameHeight = 24. * w / n
    forward = np.subtract(target, position)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(forward, right)], axis=1)
    frame = np.empty((w, w, 4), dtype=np.float32)
    total = np.zeros((n, n, 4), dtype=np.float64)
    app.frame()  # Install the camera jitter pattern before the first measured frame.
    for j in range(args.samples):
        app.frame()
        pos = graph.get_output("Visibility.posW").to_numpy().reshape(w, w, 4)
        frame[..., 3] = pos[..., 3]
        frame[..., :3] = graph.get_output("PT.color").to_numpy().reshape(w, w, 4)[..., :3]

        # All pixels share the frame's camera jitter. A sparse set of valid
        # hits is sufficient to recover its offset in pixel units.
        hits = np.flatnonzero(pos[..., 3] > .5)
        if not len(hits):
            raise RuntimeError(f"No statue visible in {view}")
        row, col = np.divmod(hits[::max(1, len(hits)//128)], w)
        q = pos[row, col, :3] - position
        xy = (q @ axes) * ((n*focal/24.) / (q @ forward))[:, None] + (w-1)*.5
        offsets = xy - np.column_stack((col, row))
        jitter = np.median(offsets, axis=0)
        if not np.all(np.abs(jitter) < .501) or np.quantile(np.abs(offsets-jitter), .95) > .003:
            raise RuntimeError(f"Unexpected {view} subpixel offset {jitter}")
        # Splat a stratified sample to its four neighbors with separable tent
        # weights. The per-pixel sum of weights is one in every frame.
        x, y = (jitter < 0.).astype(int)
        wx, wy = np.abs(jitter).astype(np.float32)
        xpart = (1.-wx)*frame[:, 1:n+1] + wx*frame[:, 2*x:2*x+n]
        total += (1.-wy)*xpart[1:n+1] + wy*xpart[2*y:2*y+n]
        if (j+1) % 128 == 0 or j+1 == args.samples:
            print(view, material, j+1, "spp", flush=True)
    result = (total/args.samples).astype(np.float32)
    rgb, mask = result[..., :3], result[..., 3]
    if not np.isfinite(result).all() or not rgb.std() or not (0. < mask.mean() < 1.):
        raise RuntimeError(f"Invalid {view} {material} mesh capture")
    np.save(folder/"pt.npy", rgb)
    np.save(folder/"pt-mask.npy", mask)
    metadata = dict(material=material, view=view, size=n, spp=args.samples, max_surface_bounces=args.bounces,
                    filter="tent", position=position, target=target, focal_length=focal, frame_height=24.,
                    coverage=float(mask.mean()), mean_rgb=rgb.mean((0,1), dtype=np.float64).tolist())
    (folder/"pt.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--view", nargs="+", choices=tuple(VIEWS), default=list(VIEWS))
    parser.add_argument("--material", nargs="+", choices=MATERIALS, default=MATERIALS)
    parser.add_argument("--out", type=Path, default=BUILD/"WeatheredStatue/experiment")
    parser.add_argument("--bounces", type=int, default=20)
    args = parser.parse_args()
    if args.size < 8 or args.samples < 1 or not 0 <= args.bounces <= 254:
        parser.error("Require size >= 8, samples >= 1, and 0 to 254 bounces.")
    app = f.Testbed(width=args.size+2, height=args.size+2, create_window=False,
                    device=f.Device(type=f.DeviceType.D3D12))
    for material in args.material:
        app.load_scene(HERE/(material+".pyscene"), build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
        count = app.scene.stats["instancedTriangleCount"]
        if count != 1107848:
            raise RuntimeError(f"Expected 1107848 statue triangles, loaded {count}")
        graph = path_tracer(app.create_render_graph(material+"PT"), args.samples, args.bounces)
        app.render_graph = graph
        for view in args.view:
            render(app, graph, view, material, args)


if __name__ == "__main__":
    main()
