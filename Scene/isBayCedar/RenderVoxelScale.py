"""Render native PT and GPIS frames at one pixel per voxel on the target plane."""
import argparse
import json
import math
from types import SimpleNamespace

import falcor as f
import numpy as np

from RenderGPIS import CAMERA, cedar_graph
from RenderPT import HERE, OUTPUT, path_tracer, render_view


DEST = OUTPUT / "voxel-scale"
GRIDS = (385, 513)


def render(renderer, samples):
    model = json.loads((HERE / "geometry/model.json").read_text(encoding="utf8"))
    lo, hi = model["bounds"]
    extent = max(b - a for a, b in zip(lo, hi))
    is_pt = renderer == "pt"
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=640, height=400, create_window=False, device=device)
    if is_pt:
        app.load_scene(HERE / "isBayCedar.pyscene", build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
        if app.scene.stats["instancedTriangleCount"] != model["triangles"] + 2:
            raise RuntimeError("Incomplete tree geometry")
    else:
        app.load_scene(CAMERA)
    camera = app.scene.camera
    # Falcor's target property references the live camera. Snapshot it before switching views.
    t = camera.target
    views = [("whole", f.float3(t.x, t.y, t.z), camera.focalLength),
             ("detail", f.float3(-33, 30.6, 8), 161.0)]
    results = {}
    graph = None
    for n in GRIDS:
        # FoliageGPISBake centers the longest side in N-1 cells with three padding cells at either end.
        h = extent / (n - 7)
        if not is_pt or graph is None:
            graph = app.create_render_graph(f"Cedar-{renderer}-{n}")
            if is_pt:
                path_tracer(graph)
            else:
                cedar_graph(graph, OUTPUT / f"cedar-{n}.vdb")
            graph.mark_output("Accumulate.output")
            app.render_graph = graph
        for view, target, focal_length in views:
            camera.target = target
            camera.focalLength = focal_length
            pos = camera.position
            d = math.hypot(pos.x - target.x, pos.y - target.y, pos.z - target.z)
            span = d * camera.frameHeight / focal_length
            # Round to the nearest exact 16:10 image and allocate it before tracing any samples.
            k = max(1, round(span / (5 * h)))
            w, height = 8 * k, 5 * k
            app.resize_frame_buffer(w, height)
            camera.aspectRatio = w / height
            name = f"{n}-{view}"
            results[name] = dict(width=w, height=height, samples=samples, target_depth=d,
                                 target=[target.x, target.y, target.z], focal_length=focal_length,
                                 voxel_size=h, pixel_size=span / height)
            print(name, results[name], flush=True)
            args = SimpleNamespace(width=w, height=height, samples=samples)
            render_view(app, graph, args, DEST / f"{name}-{renderer}.png")
    (DEST / f"{renderer}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


def compare():
    records = json.loads((DEST / "pt.json").read_text())
    if records != json.loads((DEST / "gpis.json").read_text()):
        raise ValueError("PT and GPIS settings differ")
    for view in ("whole", "detail"):
        ref = records[f"{GRIDS[0]}-{view}"]
        for prop in ("target", "focal_length", "target_depth"):
            if any(records[f"{n}-{view}"][prop] != ref[prop] for n in GRIDS[1:]):
                raise ValueError(f"Camera changed for {view}: {prop}")
    for name, item in records.items():
        def read(renderer):
            rgb = np.load(DEST / f"{name}-{renderer}.npy")
            if rgb.shape != (item["height"], item["width"], 3) or not np.isfinite(rgb).all():
                raise ValueError(f"Invalid image {name}-{renderer}")
            return rgb

        diff = read("gpis") - read("pt")
        item["linear_rgb_mae"] = float(np.abs(diff).mean())
        item["linear_rgb_rmse"] = float(np.sqrt((diff ** 2).mean()))
    data = json.dumps(records, indent=2)
    (DEST / "metrics.json").write_text(data + "\n", encoding="utf8")
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pt", "gpis", "compare"))
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("Sample count must be positive.")
    DEST.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        compare()
    else:
        render(args.mode, args.samples)
