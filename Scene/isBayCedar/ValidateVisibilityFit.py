"""Evaluate Bay Cedar VDBs on the fixed full and detail cameras.

Use the Release Python environment. For example:
    python -B Scene/isBayCedar/ValidateVisibilityFit.py --out build/isBayCedar/check --asset prior=build/isBayCedar/cedar-385.vdb

By default compare coverage to ValidateGPIS.py's 64 spp triangle masks.
Use --lit in a separate output directory for linear RGB against the 1920 x 1200 PT.
"""
import argparse
import json
from pathlib import Path
import re

import falcor as f
import numpy as np

from RenderGPIS import CAMERA, cedar_graph
from RenderPT import OUTPUT, render_view, write_png
from ValidateGPIS import WIDTH, HEIGHT, VIEWS


def reference(suffix, lit):
    name = f"cedar-pt-1920{suffix}.npy" if lit else f"cedar-mesh{suffix}.coverage.npy"
    x = np.load(OUTPUT / name)
    shape = (3 * HEIGHT, 3 * WIDTH, 3) if lit else (HEIGHT, WIDTH)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Invalid reference {name}, expected shape {shape}")
    if lit:
        return x.reshape(HEIGHT, 3, WIDTH, 3, 3).mean(axis=(1, 3))
    if x.min() < 0 or x.max() > 1 or not 0 < x.mean() < 1:
        raise ValueError(f"Invalid triangle coverage in {name}")
    return x


def metrics(x, ref, lit):
    diff = x.astype(np.float64) - ref
    mae = float(np.abs(diff).mean())
    rmse = float(np.sqrt(np.mean(diff**2)))
    if lit:
        return dict(linear_rgb_mae=mae, linear_rgb_rmse=rmse)
    return dict(coverage=float(x.mean(dtype=np.float64)), coverage_bias=float(diff.mean()),
                coverage_mae=mae, coverage_rmse=rmse)


def capture(app, graph, args, stem):
    if args.lit:
        render_view(app, graph, args, args.out / (stem + ".png"))
        return np.load(args.out / (stem + ".npy"))
    for _ in range(args.samples):
        app.frame()
    mask = graph.get_output("Accumulate.output").to_numpy().reshape(HEIGHT, WIDTH, 4)[..., 3]
    if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1 or not 0 < mask.mean() < 1:
        raise RuntimeError(f"Invalid first-hit coverage for {stem}")
    np.save(args.out / (stem + ".coverage.npy"), mask)
    pixels = np.rint(mask * 255).astype(np.uint8)
    write_png(args.out / (stem + ".coverage.png"), np.repeat(pixels[..., None], 3, axis=2))
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--lit", action="store_true", help="Evaluate lit RGB instead of coverage.")
    args = parser.parse_args()
    args.width, args.height = WIDTH, HEIGHT
    if args.samples <= 0 or args.seed < 0 or args.seed + len(VIEWS) * args.samples > 2**32:
        parser.error("Expected positive sample count and a valid 32-bit seed range.")
    assets = {}
    for item in args.asset:
        label, sep, path = item.partition("=")
        if not sep or not re.fullmatch(r"[\w.-]+", label) or label.casefold() in {k.casefold() for k in assets}:
            parser.error(f"Expected a unique filename label and a path, got {item}")
        assets[label] = Path(path).resolve(strict=True)

    refs = {view: reference(suffix, args.lit) for view, suffix in VIEWS.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(width=WIDTH, height=HEIGHT, samples=args.samples, seed=args.seed,
                  mode="linear_rgb" if args.lit else "coverage",
                  assets={label: str(path) for label, path in assets.items()},
                  views={view: {} for view in VIEWS})
    if not args.lit:
        report["mesh_coverage"] = {v: float(x.mean(dtype=np.float64)) for v, x in refs.items()}
    app = f.Testbed(width=WIDTH, height=HEIGHT, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    current = next(iter(assets.values()))
    graph = cedar_graph(app.create_render_graph("CedarVisibilityFit"), current, primary=not args.lit)
    graph.mark_output("Accumulate.output")
    app.render_graph = graph
    app.load_scene(CAMERA)
    camera = app.scene.camera
    camera.aspectRatio = WIDTH / HEIGHT
    t = camera.target
    poses = {"whole": (f.float3(t.x, t.y, t.z), camera.focalLength),
             "detail": (f.float3(-33, 30.6, 8), 161.)}
    gp = graph.get_pass("GPIS")
    for label, asset in assets.items():
        for i, (view, ref) in enumerate(refs.items()):
            camera.target, camera.focalLength = poses[view]
            # Reset both the GPIS random stream and the running average. Keep
            # RenderGPIS.py's consecutive seed ranges for the two cameras.
            options = dict(seed=args.seed + i * args.samples)
            if asset != current:
                options["sdfFile"] = str(asset)
            gp.set_properties(options)
            current = asset
            if Path(gp.properties["sdfFile"]).resolve() != asset:
                raise RuntimeError(f"Could not switch GPIS asset to {asset}")
            graph.get_pass("Accumulate").reset()
            print(f"Rendering {label} {view} at {args.samples} spp", flush=True)
            x = capture(app, graph, args, f"{label}-{view}")
            values = metrics(x, ref, args.lit)
            report["views"][view][label] = values
            print(json.dumps(values, allow_nan=False), flush=True)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
