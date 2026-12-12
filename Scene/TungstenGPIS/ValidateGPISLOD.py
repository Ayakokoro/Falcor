"""Compare baked Tungsten GPIS LODs against the original field on the same camera.

Example for a small run:
    python -B Scene/TungstenGPIS/ValidateGPISLOD.py --scene ChessSet --levels 1 --width 64 --samples 4 --frames 3
"""
import argparse
import base64
import json
import time
from pathlib import Path
from runpy import run_path

import numpy as np

from ValidateOctree import ROOT, SCENES, SEED, create_pass


LOD_DIR = ROOT / "build/TungstenGPIS/lod"
METHODS = ("point", "project", "variance", "gradient", "acf")
HIST_BINS = (12, 24)  # Equal solid angles from uniform bins in world z and azimuth.
WARMUP = 5


def benchmark(app, gp, frames):
    if not frames:
        return None
    # Identical seed sequence for timing all variants. No image readback here.
    gp.set_properties({"seed": SEED})
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    for _ in range(WARMUP):
        app.frame()
    profiler.start_capture(frames + 1)  # The first frame initializes the event lanes.
    for _ in range(frames + 1):
        app.frame()
    events = profiler.end_capture()["events"]
    profiler.enabled = False
    times = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
    if len(times) != frames or not np.isfinite(times).all() or min(times) <= 0:
        raise RuntimeError(f"Invalid GPIS GPU timestamps {times}")
    return float(np.median(times))


def capture(app, graph, gp, seed, shape, args):
    counts, depth = np.zeros((2, *shape), dtype=np.float64)
    normals, hdr = np.zeros((2, *shape, 3), dtype=np.float64)
    histogram = np.zeros(HIST_BINS, dtype=np.float64)
    first = np.zeros(shape, dtype=np.float64)
    timing = {}
    for primary in (True, False):
        # The shader suppresses ground hits for primary rays. Keep the ground
        # define enabled in both modes to avoid changing the compiled program.
        gp.set_properties({"seed": seed, "sdfPrimaryNormals": primary, "sdfPrimaryDistance": primary})
        if gp.properties.get("sdfPrimaryNormals") != primary:
            raise RuntimeError("Rebuild LatticeGPISPass with sdfPrimaryNormals support.")
        for sample in range(args.samples):
            app.frame()
            rgba = graph.get_output("GPIS.color").to_numpy().reshape(*shape, 4)
            if not np.isfinite(rgba).all():
                raise RuntimeError("Non-finite GPIS output")
            if not primary:
                hdr += rgba[..., :3]
                continue
            hit = rgba[..., 3] >= 0
            counts += hit
            if sample < args.samples // 2:
                first += hit
            depth[hit] += rgba[..., 3][hit]
            n = rgba[..., :3][hit].astype(np.float64)
            if not np.allclose(np.linalg.norm(n, axis=1), 1., atol=1.e-3):
                raise RuntimeError("Expected unit world normals on primary hits")
            normals[hit] += n
            azimuth = np.arctan2(n[:, 1], n[:, 0]) % (2 * np.pi)
            histogram += np.histogram2d(n[:, 2].clip(-1, 1), azimuth,
                                        bins=HIST_BINS, range=((-1, 1), (0, 2 * np.pi)))[0]
        timing["primary_ms" if primary else "lit_ms"] = benchmark(app, gp, args.frames)
    hits = np.maximum(1., counts)
    n = args.samples // 2
    splits = np.stack((first / max(n, 1), (counts - first) / (args.samples - n)))
    return dict(coverage=counts / args.samples, coverage_splits=splits, depth=depth / hits, normal=normals / hits[..., None],
                histogram=histogram / max(1., counts.sum()), hdr=hdr / args.samples), timing


def display(rgb):
    # Apply the same fixed exposure, per-channel Reinhard curve and gamma to all frame averages.
    x = np.maximum(0., rgb)
    return (x / (1. + x)) ** (1. / 2.2)


def compare(data, ref):
    cov = data["coverage"]
    weights = np.minimum(cov, ref["coverage"])
    depth = data["depth"] - ref["depth"]
    n, r = data["normal"], ref["normal"]
    # Angles compare mean directions. The vector metric also retains differences
    # in the length of the mean normal, e.g. from different slope distributions.
    valid = (np.linalg.norm(n, axis=-1) > 1.e-8) & (np.linalg.norm(r, axis=-1) > 1.e-8)
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(n, r), axis=-1), (n * r).sum(axis=-1)))

    def weighted_mean(values, weight=weights):
        return float(np.average(values, weights=weight)) if weight.any() else None

    row = dict(coverage=float(cov.mean()), coverage_bias=float((cov - ref["coverage"]).mean()),
               mean_depth=weighted_mean(data["depth"], cov), depth_mae=weighted_mean(np.abs(depth)),
               normal_angle_deg=weighted_mean(angle, weights * valid),
               normal_mean_l2=weighted_mean(np.linalg.norm(n - r, axis=-1)),
               normal_hist_tv=float(.5 * np.abs(data["histogram"] - ref["histogram"]).sum()) if cov.any() else None)
    # Independent halves of the paired hit-mask differences. Their cross product
    # estimates squared systematic coverage error without the within-pair variance.
    splits = data["coverage_splits"] - ref["coverage_splits"]
    row["coverage_split_mse"] = float(np.mean(splits[0] * splits[1]))
    row["tm_foreground_mae"] = weighted_mean(
        np.abs(display(data["hdr"]) - display(ref["hdr"])).mean(axis=-1), ref["coverage"])
    for label, diff in (("coverage", cov - ref["coverage"]), ("hdr", data["hdr"] - ref["hdr"]),
                        ("tm", display(data["hdr"]) - display(ref["hdr"]))):
        row[label + "_mae"] = float(np.mean(np.abs(diff)))
        row[label + "_rmse"] = float(np.sqrt(np.mean(np.square(diff))))
    return row


def preview(data, normal=False):
    if normal:
        rgb = (.5 + .5 * data["normal"]) * data["coverage"][..., None]
    else:
        rgb = display(data["hdr"])
    return np.rint(255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def write_grid(path, grid, images, write_png):
    h, w = images["L0"].shape[:2]
    # The SVG labels the same PNG without requiring a font package in Falcor's Python.
    row_height = h + 21
    pixels = np.full((row_height * len(grid), (w + 3) * max(map(len, grid)), 3), 245, dtype=np.uint8)
    labels = []
    for i, row in enumerate(grid):
        for j, label in enumerate(row):
            x, y = j * (w + 3), i * row_height
            pixels[y + 18:y + 18 + h, x:x + w] = images[label]
            labels.append(f'<text x="{x + w/2}" y="{y + 13}">{label}</text>')
    write_png(path, pixels)
    height, width = pixels.shape[:2]
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'font-family="sans-serif" font-size="{min(12, w/7)}" text-anchor="middle">'
           f'<image href="data:image/png;base64,{encoded}" width="{width}" height="{height}"/>' + "".join(labels) + "</svg>")
    path.with_suffix(".svg").write_text(svg, encoding="utf-8")


def validate(args):
    import falcor as f

    write_png = run_path(str(ROOT / "Scene/MountainCloud/RenderSunrise.py"))["write_png"]
    name = args.scene
    folder = ROOT / "Scene" / name
    height = max(1, round(args.width / SCENES[name][0]))
    lod_dir = LOD_DIR / name
    out = args.output or lod_dir / "validation"
    out.mkdir(parents=True, exist_ok=True)
    grid = [["L0", "L0-noise"] + [f"L{level}-{method}" for method in args.methods] for level in args.levels]
    cases = [("L0", 0, "reference", SEED), ("L0-noise", 0, "noise", SEED + max(args.samples, 1_000_000))]
    cases += [(f"L{level}-{method}", level, method, SEED) for level in args.levels for method in args.methods]
    extras = []
    for label in getattr(args, "extra_cases", ()):
        if label not in {c[0] for c in cases}:
            level, method = label.split("-")
            cases.append((label, int(level[1:]), method, SEED))
            extras.append(label)
    if extras:
        grid.append(["L0", "L0-noise", *extras])

    app = f.Testbed(width=args.width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph(name)
    gp = create_pass(graph, folder, name, lattice_mode=args.lattice_mode)
    gp.set_properties({"sdfGroundEnabled": True, "tabulatedOctree": True, "tabulatedOctreeSigma": 3.})
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(folder / f"{name}.pyscene")
    app.scene.camera.aspectRatio = args.width / height
    app.frame()
    keys = ("latticeMode", "latticeBaseEll", "latticeSpacingInEll", "kernelRadiusInEll", "latticePairCapacity",
            "tabulatedOctree", "tabulatedOctreeSigma")
    report = dict(scene=name, width=args.width, height=height, samples=args.samples, frames=args.frames,
                  warmup=WARMUP, settings={k: gp.properties[k] for k in keys}, grid=grid, rows=[],
                  normal_histogram_bins_z_azimuth=HIST_BINS, geometry_weights="min of the two per-pixel coverages",
                  tm="Per-channel Reinhard followed by gamma 1/2.2 on mean linear RGB")
    images = {}
    ref = None
    for label, level, method, seed in cases:
        start = time.perf_counter()
        print(name, args.width, label, time.strftime("%H:%M:%S"), flush=True)
        asset = lod_dir / f"{label}.gpis" if level else folder / f"{name}.gpis"
        if level:
            gp.set_properties({"sdfFile": str(asset.resolve(strict=True))})
        data, timing = capture(app, graph, gp, seed, (height, args.width), args)
        if ref is None:
            if not data["coverage"].any():
                raise RuntimeError("The camera missed the original GPIS field")
            ref = data
        row = dict(label=label, level=level, method=method, seed=seed, bytes=asset.stat().st_size,
                   **compare(data, ref), **timing)
        if args.samples < 2:
            row["coverage_split_mse"] = None
        report["rows"].append(row)
        images[label] = preview(data)
        write_png(out / f"{label}.png", images[label])
        write_png(out / f"{label}-normals.png", preview(data, normal=True))
        np.savez_compressed(out / f"{label}.npz", **{k: v.astype(np.float32) for k, v in data.items()})
        (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"{label} done in {time.perf_counter()-start:.1f}s", row, flush=True)
    if not getattr(args, "skip_grid", False):
        write_grid(out / "comparison.png", grid, images, write_png)
    print(out / "metrics.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("DragonGPIS", "ChessSet"), default="DragonGPIS")
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--frames", type=int, default=6, help="Timed frames per output. Use 0 to skip GPU timing.")
    parser.add_argument("--lattice-mode", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--levels", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--extra-cases", nargs="+", default=[], choices=[f"L{i}-{m}" for i in range(1, 5) for m in METHODS],
                        help="Include specific extra cases in the same camera and reference run.")
    parser.add_argument("--skip-grid", action="store_true", help="Only write individual images and metrics.")
    parser.add_argument("--output", type=Path, help="Defaults to build/TungstenGPIS/lod/<scene>/validation.")
    args = parser.parse_args()
    if min(args.width, args.samples) < 1 or args.frames < 0:
        parser.error("Choose positive width and samples and a non-negative frame count.")
    validate(args)
