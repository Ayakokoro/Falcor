"""Measure the 0.84 and 0.99 ACF split limits on paired first-hit rays.

Run with the Falcor Release Python environment from the repository root.
    python -B Scene/PerforatedLayers/ValidateACFSplit.py --size 64 --samples 256 --rear both
"""
import argparse
import json
from pathlib import Path
from runpy import run_path
import subprocess
from tempfile import TemporaryDirectory

import falcor as f
import numpy as np

import ValidateMultiscaleACF as acf


LIMITS = {"Beta84": .84, "Beta99": .99}
LABELS = {"Fine": "精细场", "Mean": "粗均值", "Beta84": "β ≤ 0.84", "Beta99": "β ≤ 0.99"}
WARMUP = 5


def profile(app, gp, frames):
    gp.set_properties({"seed": acf.SEED})
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False
    try:
        for _ in range(WARMUP):
            app.frame()
        profiler.start_capture(frames + 1)  # One frame initializes the profiler lanes.
        for _ in range(frames + 1):
            app.frame()
        events = profiler.end_capture()["events"]
    finally:
        profiler.enabled = False
    timings = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
    if len(timings) != frames or not np.isfinite(timings).all() or min(timings) <= 0:
        raise RuntimeError(f"Invalid GPIS timing {timings}")
    return dict(median_ms=float(np.median(timings)), frames_ms=list(map(float, timings)))


def summarize(results, roi):
    cropped = {mode: value[:, roi] for mode, value in results.items()}

    def means(samples):
        albedo, rear, through = samples.mean(axis=(0, 1))
        if rear + through <= 0:
            raise RuntimeError("No ray in the selected footprint passed the front half")
        return dict(mean_albedo=albedo, first_front=1. - rear - through, first_rear=rear,
                    through=through, rear_given_front_pass=rear / (rear + through))

    rows = {}
    for mode, value in cropped.items():
        delta = value - cropped["Fine"]
        rmse = np.sqrt((delta.mean(axis=0)**2).mean(axis=0))
        rows[mode] = dict(**means(value), rmse_vs_fine=dict(zip(acf.KEYS, rmse)),
                          debiased_mse_vs_fine=dict(zip(acf.KEYS, acf.mse(delta))))

    # Paired jackknife for both the conditional probability (ratio of sums)
    # and the change in squared error with the within-batch noise removed.
    def change(index):
        def values(mode):
            x = cropped[mode][index]
            return np.r_[list(means(x).values()), acf.mse(x - cropped["Fine"][index])]
        return values("Beta99") - values("Beta84")

    idx = np.arange(acf.BATCHES)
    diff = change(idx)
    se = np.std([change(idx != i) for i in idx], axis=0) * np.sqrt(acf.BATCHES - 1)
    keys = list(means(cropped["Fine"])) + ["mse_" + k for k in acf.KEYS]
    return dict(modes=rows, beta99_minus_beta84=dict(zip(keys, diff)), paired_se=dict(zip(keys, se)))


def match_spacing(assets, stats, out):
    # OpenVDB rewrites only the shared conservative bounds in the controls.
    # Keep the original native-spacing bakes for inspection.
    compile_baker = run_path(str(acf.ROOT / "Scene/TungstenGPIS/Bake.py"))["compile_baker"]
    with TemporaryDirectory(dir=out) as scratch:
        exe = compile_baker(Path(scratch), Path(__file__).with_name("MatchACFSpacing.cpp").resolve(), "MatchACFSpacing.exe")
        controls = {}
        for mode, source in assets.items():
            target = Path(scratch) / source.name
            other = assets["Beta99" if mode == "Beta84" else "Beta84"]
            subprocess.run([exe, source, other, target], check=True)
            controls[mode] = source.with_name(source.stem + "-common.vdb")
            target.replace(controls[mode])
            data = dict(f.read_mesh_acf_stats(controls[mode]))
            stats[mode]["NativeSpacing"] = stats[mode]["Spacing"]
            stats[mode]["Spacing"] = data["Spacing"]
        if stats["Beta84"]["Spacing"] != stats["Beta99"]["Spacing"]:
            raise ValueError("Mismatched lattice steps in common-spacing controls")
    return controls


def render(app, args, rear, out, roi):
    mesh = acf.MESH if rear == "solid" else acf.aligned_mesh(out / "aligned-mesh")
    assets = {k: out / f"{rear}-{k}.vdb" for k in LIMITS}
    stats = {}
    for mode, limit in LIMITS.items():
        print("Baking", assets[mode], flush=True)
        fit = acf.bake(mesh, assets[mode], args, range_cells=args.acf_range_cells, split_limit=limit)
        if abs(fit["SplitLimit"] - limit) > 1.e-6 or fit["MaxSplit"] > limit + 1.e-6:
            raise ValueError(f"Unexpected {mode} split limits {fit}")
        stats[mode] = fit
    if args.match_spacing:
        assets = match_spacing(assets, stats, out)
    graph = app.create_render_graph("Split_" + rear)
    gp = graph.create_pass("GPIS", "LatticeGPISPass", dict(
        sdfFile=str(assets["Beta84"]), sdfLOD="fine", sdfDirectionalKernel=True, sdfGroundEnabled=False,
        sdfMaterialMode="coupled", sdfPrimaryAlbedo=True, sdfPrimaryDistance=True))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    results, timings = {}, {}
    # Multi uses the currently loaded dual-scale field. Long explicitly switches files.
    for mode, preset in zip(LABELS, ("Fine", "Mean", "Multi", "Long")):
        print(rear, mode, flush=True)
        asset = assets.get(mode, assets["Beta84"])
        results[mode] = acf.capture(app, graph, gp, args, preset, asset)
        if mode in LIMITS:
            timings[mode] = profile(app, gp, args.frames)
            print("GPIS median ms", timings[mode]["median_ms"], flush=True)
        for i, key in enumerate(acf.KEYS):
            pixels = results[mode][..., i].mean(axis=0)
            acf.write_image(out / f"{rear}-{mode}-{key}.png", np.repeat(pixels[..., None], 3, axis=2),
                            np.ones_like(pixels, bool))
    return dict(**summarize(results, roi), acf=stats, gpu=timings)


def row(label, cells):
    return f"<tr><th>{label}</th>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"


def panel(rear, metrics):
    title = "实心后板" if rear == "solid" else "双层对齐孔"
    stats, modes = metrics["acf"], metrics["modes"]
    html = [f"<h2>{title}</h2><table>", row("烘焙与渲染", [LABELS[k] for k in LIMITS])]
    for label, key, fmt in (("实际最大 β", "MaxSplit", ".4f"), ("β 超过 0.84 的节点", "ExtendedNodes", ",.0f"),
                            ("沿线格距 Δ", "Spacing", ".7f")):
        html.append(row(label, [format(stats[k][key], fmt) for k in LIMITS]))
    html.append(row("GPIS 耗时中位数", [f'{metrics["gpu"][k]["median_ms"]:.3f} ms' for k in LIMITS]))
    for label, prefix in (("局部", ""), ("跨体素", "Voxel"), ("跨表面", "Surface")):
        for fold, suffix in (("", "训练"), ("Validation", "验证")):
            key = prefix + fold
            metric = key + ("LongRMSE" if prefix else "MultiRMSE")
            samples = key + "Pairs" if key else "Nodes"
            scores = [f"{stats[k][metric]:.5f}" if stats[k][samples] else "—" for k in LIMITS]
            html.append(row(f"{label}{suffix} RMSE", scores))
    html.append("</table>")
    if stats["Beta84"]["Spacing"] != stats["Beta99"]["Spacing"]:
        html.append("<p><strong>两份文件的格距不同。</strong> 渲染结果与耗时同时受核宽度和采样间距影响。</p>")
    html.extend(["<table>", row("首碰结果", LABELS.values())])
    for label, key in zip(("反照率", "首碰后板", "同时通过"), acf.KEYS):
        html.append(row(label, [f'<img alt="{label} {LABELS[k]}" src="{rear}-{k}-{key}.png">' for k in LABELS]))
    labels = {"mean_albedo": "平均反照率", "first_rear": "首碰后板", "through": "同时通过",
              "rear_given_front_pass": "通过前板后命中后板"}
    for key, label in labels.items():
        html.append(row(label, [f"{modes[k][key]:.4%}" for k in LABELS]))
    for label, key in zip(("反照率", "首碰后板", "双板透射率"), acf.KEYS):
        html.append(row(label + " RMSE", [f'{modes[k]["rmse_vs_fine"][key]:.5f}' for k in LABELS]))
        labels["mse_" + key] = label + " MSE"
    html.extend(["</table><details open><summary>提高 β 上限后的变化</summary><table>",
                 row("指标", ["0.99 减去 0.84", "配对标准误"])])
    for key, label in labels.items():
        html.append(row(label, [f'{metrics["beta99_minus_beta84"][key]:+.5g}', f'{metrics["paired_se"][key]:.4g}']))
    html.append("</table></details>")
    return "".join(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=acf.ROOT / "build/PerforatedLayers/acf-split")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--match-spacing", action="store_true",
                        help="Use a shared conservative minimum length for both bakes (requires MSVC).")
    parser.add_argument("--rear", choices=("solid", "aligned", "both"), default="both")
    parser.set_defaults(fine=129, coarse=17, acf_range_cells=8, sigma=.002, ell=.045, moment_fit="surface")
    args = parser.parse_args()
    if args.size < 8 or args.samples < acf.BATCHES or args.samples % acf.BATCHES or args.frames <= 0:
        parser.error(f"Use size >= 8, a positive multiple of {acf.BATCHES} samples and positive timing frames.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pixel = acf.CAMERA_Z * acf.FRAME_HEIGHT / (acf.FOCAL * args.size)
    center = np.abs((np.arange(args.size) + .5 - args.size / 2) * pixel) <= acf.ROI_HALF_WIDTH
    roi = center[:, None] & center[None, :]
    report = dict(settings={k: v for k, v in vars(args).items() if k != "output"}, seed=acf.SEED,
                  roi_pixels=int(roi.sum()), roi_half_width_at_z0=acf.ROI_HALF_WIDTH, batches=acf.BATCHES,
                  depth_split_z=acf.SPLIT, warmup=WARMUP, cases={})
    spacing = "两组共用较小的格距，Δ = 0.5 × 两份文件中较小的最短长度下界。" if args.match_spacing else "各文件取 Δ = 0.5 × 最短长度下界。"
    html = ["""<!doctype html><html lang="zh"><meta charset="utf-8"><title>双层板的尺度分离上限</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#172f43;max-width:980px;margin:3em auto;padding:0 1em}
table{width:100%;table-layout:fixed;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:1em 0}
td,th{padding:.3em;text-align:center;border-bottom:1px solid #cbd7df}img{width:100%;image-rendering:pixelated}
tr:first-child,th{background:#eff5f7}tr:first-child{font-weight:bold}summary{cursor:pointer;color:#14605b}
h2{margin-top:2em}strong{color:#8e4718}</style><h1>双层板的尺度分离上限</h1>""",
            f"<p>129³ → 17³ 节点，搜索半径 8 个粗体素。精细先验 σ = {args.sigma}，ℓ = {args.ell}。"
            f"各组共享相机种子，{args.size} × {args.size}，每像素 {args.samples} 个样本。"
            f"{spacing}单独计时预热 {WARMUP} 帧，再测 {args.frames} 帧 1 spp 的 GPIS 首碰通道，排除读回。</p>",
            "<p>局部验证留出第 3 步的距离，长距离验证留出约四分之一的采样线。图像显示首碰反照率与概率，未加光照。"
            "统计区域为 z = 0 平面上横纵坐标在 ±0.85 内的像素中心，未命中按黑色计，按板间中面划分前后。"
            "条件命中率取后板首碰数除以后板首碰与全程通过的总数。</p>"
            "<p>图像 RMSE 以精细场为参考，包含采样噪声。变化表使用线性值，MSE 已校正采样噪声，"
            "标准误由 8 个配对批次逐批留一估计。<a href='metrics.json'>原始指标与逐帧计时</a></p>"]
    app = f.Testbed(width=args.size, height=args.size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(acf.SCENE / "PerforatedLayers.pyscene")
    app.scene.camera.aspectRatio = 1.
    for rear in (("solid", "aligned") if args.rear == "both" else (args.rear,)):
        metrics = render(app, args, rear, out, roi)
        report["cases"][rear] = metrics
        html.append(panel(rear, metrics))
        (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (out / "report.html").write_text("\n".join(html) + "</html>", encoding="utf-8")
    print(out / "report.html")


if __name__ == "__main__":
    main()
