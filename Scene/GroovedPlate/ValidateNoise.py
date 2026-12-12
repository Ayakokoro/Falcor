"""Validate first-hit logit RGB residuals at one coarse cell per pixel."""
import argparse
import json

import falcor as f
import numpy as np

from Generate import SWATCHES, write_png
from RenderGPIS import ASSETS, HERE, NOISE_DIR, SCENE, bake
from Validate import H, ROI, W, display, splat, view


SEED = 45157
PALETTE = [(65, 118, 209), (194, 194, 84), (217, 132, 135), (109, 172, 122)]


def striped_albedo():
    # Both top patches map 0.04 of the U axis along the length of the plate.
    # Fifteen repeats across that span give one full color cycle per 0.08 cell.
    path = NOISE_DIR / "stripes.png"
    period = np.repeat(np.array(PALETTE, dtype=np.uint8), 9, axis=0)
    row = np.tile(period, (15 * 25, 1))
    row[2 * len(row) // 3:] = SWATCHES[2]
    if not path.exists() or path.stat().st_mtime < (HERE / "ValidateNoise.py").stat().st_mtime:
        NOISE_DIR.mkdir(parents=True, exist_ok=True)
        write_png(path, np.tile(row, (4, 1, 1)))
    return path, row


def assets(rebake):
    stripes, row = striped_albedo()
    return {
        "original": bake(rebake, material_noise=True),
        "stripes": bake(rebake, material_noise=True, albedo=stripes),
    }, row


def renderer(asset):
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=W, height=H, create_window=False, device=device)
    app.load_scene(SCENE)
    graph = app.create_render_graph("Material noise")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "sdfFile": str(asset), "sdfLOD": "filtered", "sdfMaterialMode": "coupled",
        "sdfPrimaryAlbedo": True, "sdfPrimaryDistance": True, "sdfDirectionalKernel": True, "seed": SEED,
    })
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    view(app, 0.)
    return app, graph, gp


def linear(pixels):
    s = np.asarray(pixels, dtype=np.float64) / 255.
    return np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)


def logit(rgb):
    x = np.clip(rgb, 1.e-5, 1. - 1.e-5)
    return np.log(x / (1. - x))


def mesh_samples(app, samples, row):
    # Use the same UVs for both atlases. Both are constant along V.
    graph = app.create_render_graph("Triangle reference")
    graph.create_pass("Mesh", "GBufferRT", {"samplePattern": "Stratified", "sampleCount": 256})
    graph.mark_output("Mesh.posW")
    graph.mark_output("Mesh.texC")
    app.render_graph = graph
    view(app, 0.)
    textures = {"original": linear(np.repeat(SWATCHES, 16, axis=0)), "stripes": linear(row)}
    result = {key: np.zeros((samples, H, W, 4), np.float32) for key in textures}
    images = {key: np.zeros((H, W, 4)) for key in textures}
    for frame in range(samples):
        app.frame()
        pos = graph.get_output("Mesh.posW").to_numpy()
        hit = pos[..., 3] > 0.
        u = graph.get_output("Mesh.texC").to_numpy()[..., 0][hit].astype(np.float64)
        for key, texels in textures.items():
            t = u * len(texels) - .5
            i = np.floor(t).astype(int)
            f = (t - i)[:, None]
            rgba = result[key][frame]
            rgba[hit, :3] = (1. - f)*texels[i % len(texels)] + f*texels[(i + 1) % len(texels)]
            rgba[..., 3] = hit
            splat(images[key], pos, rgba, 0.)
    return {key: (buf, images[key] / samples) for key, buf in result.items()}


def render(app, graph, gp, mode, samples):
    gp.set_properties({"sdfMaterialMode": mode, "seed": SEED})
    frames = np.empty((samples, H, W, 4), np.float32)
    for frame in frames:
        app.frame()
        frame[:] = graph.get_output("GPIS.color").to_numpy()
    if not np.isfinite(frames).all():
        raise ValueError(f"Nonfinite GPIS sample in {mode}")
    return frames


def hits(frames):
    interior = frames[(slice(None), *ROI)]
    hit = interior[..., 3] > 0
    if hit.mean() < .99:
        raise ValueError("Unexpected holes in plate interior")
    return interior[hit, :3].astype(np.float64)


def cov(rgb):
    return np.cov(rgb.T, bias=True)


def measure(key, refs, a, b):
    mesh, ref_image = refs
    np.testing.assert_array_equal(a[..., 3], b[..., 3], err_msg="Material changed first-hit depth")
    target = hits(mesh)
    matrix = cov(logit(target))
    out = {"identical_depth_samples": int(a[..., 3].size)}
    for mode, frames in [("mesh", mesh), ("coupled", a), ("stochastic", b)]:
        image = ref_image if mode == "mesh" else frames.mean(axis=0, dtype=np.float64)
        display(f"{key}-{mode}-single", frames[0], NOISE_DIR)
        display(f"{key}-{mode}", image, NOISE_DIR)
        rgb = hits(frames)
        sigma = cov(logit(rgb))
        out[mode] = {
            "mean_rgb": rgb.mean(0).tolist(), "std_rgb": rgb.std(0).tolist(),
            "mean_mae": float(np.abs(rgb.mean(0) - target.mean(0)).mean()),
            "image_mae": float(np.abs(image[ROI][..., :3] - ref_image[ROI][..., :3]).mean()),
            "cov_logit": sigma.tolist(),
            "relative_cov_error": float(np.linalg.norm(sigma - matrix) / np.linalg.norm(matrix)),
        }
        print(key, mode, "mean", rgb.mean(0).round(4), "std", rgb.std(0).round(4),
              "cov error", round(out[mode]["relative_cov_error"], 5), flush=True)
    # Subtract the paired deterministic logit at the same exact surface hit.
    x, y = hits(a), hits(b)
    out["noise_rgb_rms"] = float(np.sqrt(np.mean((x - y)**2)))
    if key == "stripes":
        residual = logit(y) - logit(x)
        out["residual_mean"] = residual.mean(0).tolist()
        out["residual_cov"] = cov(residual).tolist()
    return out


def benchmark(app, gp):
    # Measure the render pass alone. Balance ordering, avoid texture readbacks.
    app.resize_frame_buffer(320, 200)
    view(app, 0.)
    p = app.profiler
    p.enabled = True
    p.paused = False
    batches = {"coupled": [], "stochastic": []}
    for mode in ["coupled", "stochastic", "stochastic", "coupled"] * 2:
        gp.set_properties({"sdfMaterialMode": mode, "seed": SEED})
        for _ in range(16):
            app.frame()
        p.start_capture(65)
        for _ in range(65):
            app.frame()
        events = p.end_capture()["events"]
        records = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
        if not records or min(records) <= 0 or not np.all(np.isfinite(records)):
            raise ValueError("Invalid GPU timestamps")
        batches[mode].append(records)
    p.enabled = False
    result = {}
    for mode, data in batches.items():
        result[mode] = {"frames": int(np.size(data)), "median_ms": float(np.median(data)),
                        "p95_ms": float(np.percentile(data, 95)), "batch_medians_ms": np.median(data, axis=1).tolist()}
    print("GPU 320x200", result, flush=True)
    return result


def validate(samples, rebake, time_gpu):
    paths, row = assets(rebake)
    app, graph, gp = renderer(paths["original"])
    refs = mesh_samples(app, samples, row)
    app.render_graph = graph
    view(app, 0.)
    report = {"spp": samples, "width": W, "height": H, "seed": SEED}
    for key, asset in paths.items():
        if key != "original":
            gp.set_properties({"sdfFile": str(asset)})
        a, b = [render(app, graph, gp, mode, samples) for mode in ("coupled", "stochastic")]
        np.testing.assert_array_equal(render(app, graph, gp, "auto", 4), b[:4])
        report[key] = measure(key, refs[key], a, b)
    # On files lacking the optional grids the stochastic mode must remain usable.
    old = ASSETS["surface"]
    if not old.exists():
        old = bake()
    gp.set_properties({"sdfFile": str(old)})
    np.testing.assert_array_equal(render(app, graph, gp, "coupled", 8),
                                  render(app, graph, gp, "stochastic", 8))
    report["old_file_fallback"] = True
    gp.set_properties({"sdfFile": str(paths["stripes"])})
    if time_gpu:
        report["gpu"] = benchmark(app, gp)
    data = json.dumps(report, indent=2, allow_nan=False)
    (NOISE_DIR / "metrics.json").write_text(data + "\n", encoding="utf8")
    template = (HERE / "NoiseCompare.html.in").read_text(encoding="utf8")
    (NOISE_DIR / "compare.html").write_text(template.replace("__REPORT__", data), encoding="utf8")
    mixed = report["stripes"]
    assert report["original"]["noise_rgb_rms"] < .01
    assert max(abs(x) for x in mixed["residual_mean"]) < .03
    assert mixed["stochastic"]["relative_cov_error"] < .1
    assert mixed["stochastic"]["mean_mae"] < mixed["coupled"]["mean_mae"]
    assert mixed["stochastic"]["image_mae"] < mixed["coupled"]["image_mae"]
    print("Passed", NOISE_DIR / "compare.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--rebake", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0 or args.samples % 256:
        parser.error("Use complete rounds of 256 stratified mesh samples")
    validate(args.samples, args.rebake, not args.skip_benchmark)
