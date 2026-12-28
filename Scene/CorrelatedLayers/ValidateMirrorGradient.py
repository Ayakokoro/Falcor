"""Dragon mirror with a tilted square emitter. Compare paired gradient proposals.

    python -B Scene/CorrelatedLayers/ValidateMirrorGradient.py --size 1 --spp 96
    python -B Scene/CorrelatedLayers/ValidateMirrorGradient.py --size 5 --seed 1000 2000 --check-sigma 4

Each seed starts a disjoint range of spp consecutive frames. A paired test of
the image means is a consistency check and cannot establish unbiasedness.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from Fields import ROOT, SEED, falcor
from Render import display, png
from ValidateFCC import timings
from ValidateLatticeLighting import MODES, Y


LABELS = {"bsdf": "原始横向梯度", "nee": "面光源引导", "mis": "梯度与面光源 MIS"}


def capture(app, graph, gp, args, mode):
    nee, mis, _ = MODES[mode]
    settings = dict(useMirrorNEE=True, useNEE=nee, useMIS=mis, shaderballReference=True,
                    shaderballSize=args.size, shaderballEnvScale=args.env_scale)
    gp.set_properties(dict(settings, seed=args.seed[0]))
    props = gp.properties
    for key, value in settings.items():
        if key not in props or not np.isclose(props[key], value):
            raise RuntimeError(f"Expected {key}={value}, got {props.get(key)}")
    # Profile the complete pass with no readback, then replay identical frame
    # seeds for all estimators. No warmup frames enter the image statistics.
    gpu = timings(app, args, "lattice")["GPIS"]
    mean = np.zeros((args.height, args.width, 3))
    m2 = np.zeros(mean.shape[:2])
    frames = []
    for seed in args.seed:
        gp.set_properties(dict(seed=seed ^ 1))
        gp.set_properties(dict(seed=seed))
        for i in range(args.spp):
            app.frame()
            rgba = graph.get_output("GPIS.color").to_numpy().reshape(args.height, args.width, 4)
            if not np.isfinite(rgba).all():
                raise RuntimeError(f"Nonfinite color in {mode}, seed {seed}, frame {i}")
            rgb = rgba[..., :3]
            frames.append(rgb.mean(axis=(0, 1), dtype=float) @ Y)
            delta = rgb - mean
            n = len(frames)
            mean += delta / n
            m2 += (delta @ Y) ** 2 * ((n - 1) / n)
    frames = np.asarray(frames)
    variance = m2 / (len(frames) - 1)
    if frames.mean() <= 0 or variance.mean() <= 0:
        raise RuntimeError(f"No measurable lighting variation for {mode}. Increase --spp or --size.")
    png(display(mean), args.out / f"{mode}.png")
    np.savez_compressed(args.out / f"{mode}.npz", rgb=mean, variance_y=variance)
    return dict(settings=settings, gpu_ms_per_spp=gpu, frame_means_y=frames.tolist(),
                mean_y=float(frames.mean()), se_y=float(frames.std(ddof=1) / np.sqrt(len(frames))),
                mean_pixel_variance_y=float(variance.mean()))


def write_html(args, report):
    rows, figures = [], []
    for mode, row in report["results"].items():
        title = LABELS[mode]
        figures.append(f'<a href="{mode}.png"><img src="{mode}.png" alt="{title}">{title}</a>')
        rows.append(f'<tr><td><a href="{mode}.npz">{title}</a></td><td>{row["mean_y"]:.6g}</td>'
                    f'<td>{row["delta_y"]:+.3g} ± {row["delta_se"]:.3g}</td>'
                    f'<td>{row["mean_pixel_variance_y"]:.5g}</td><td>{row["variance_ratio"]:.4g}×</td>'
                    f'<td>{row["gpu_ms_per_spp"]["median_ms"]:.3f}</td>'
                    f'<td>{row["variance_time_ratio"]:.4g}×</td></tr>')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dragon · 理想镜面与横向梯度采样</title>
<style>
body{{font:15px/1.6 system-ui,sans-serif;background:#13191d;color:#eef4f6;max-width:1160px;margin:30px auto;padding:0 16px}}
a{{color:#9fe4d5;text-decoration:none}}p{{color:#bdcdd4}}section{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center}}
img{{width:100%;display:block;margin-bottom:6px}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}
td,th{{font-variant-numeric:tabular-nums;text-align:right;padding:10px;border-bottom:1px solid #394749}}td:first-child,th:first-child{{text-align:left}}
@media(max-width:680px){{section{{grid-template-columns:1fr}}}}
</style><h1>Dragon · 理想镜面与横向梯度采样</h1>
<p>一维 Lattice 模式 {args.lattice_mode} · {args.width} × {args.height} · {report["total_spp"]} spp ·
面光源边长 {args.size:g} · 环境光倍率 {args.env_scale:g} · 无地面和方向光</p>
<section>{''.join(figures)}</section>
<div><table><thead><tr><th>采样策略</th><th>平均亮度</th><th>亮度差 ± 配对标准误</th><th>像素方差均值</th>
<th>方差比</th><th>GPU 毫秒/帧</th><th>方差时间积比</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>每组使用相同的随机种子。对每个像素沿帧计算线性亮度方差，再对全图取平均。亮度差来自同一帧的全图均值配对。
所有比值均以原始横向梯度为基准，越小越好。图像未降噪，预览统一色调映射。</p>
<p>GPU 时间取预热后 {args.frames} 帧的完整 GPIS 通道中位数，不含回读。方差时间积用于估计等时效率。
点击表格中的策略可下载线性 RGB 和方差。<a href="report.json">查看逐帧数据</a></p></html>"""
    (args.out / "index.html").write_text(html, encoding="utf-8")


def run(args):
    args.height = max(1, round(args.width / 2))
    args.out.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "Scene/DragonGPIS"
    f = falcor()
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / "DragonGPIS.pyscene")
    app.scene.camera.aspectRatio = args.width / args.height
    graph = app.create_render_graph("MirrorGradient")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", dict(
        sdfFile=str(folder / "DragonGPIS.gpis"), shaderballReference=True, sdfBSDF="ggx",
        sdfSunEnabled=False, sdfSkyLighting=False, sdfUseSceneEnvMap=False, sdfGroundEnabled=False,
        latticeMode=args.lattice_mode, latticePairCapacity=64, latticeBaseEll=f.float2(1., 0.),
        latticeSpacingInEll=.5, kernelRadiusInEll=3., tabulatedOctree=True, tabulatedOctreeSigma=3.,
        useRussianRoulette=True, russianRouletteStartBounce=3))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    report = dict(scene="DragonGPIS", gpu=app.device.info.adapter_name, args=vars(args),
                  total_spp=args.spp * len(args.seed), reference="bsdf", results={})
    failed = []
    for mode in LABELS:
        print(mode, flush=True)
        row = report["results"][mode] = capture(app, graph, gp, args, mode)
        ref = report["results"]["bsdf"]
        delta = np.asarray(row["frame_means_y"]) - ref["frame_means_y"]
        ratio = row["mean_pixel_variance_y"] / ref["mean_pixel_variance_y"]
        cost = row["gpu_ms_per_spp"]["median_ms"] / ref["gpu_ms_per_spp"]["median_ms"]
        row.update(delta_y=float(delta.mean()), delta_se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
                   variance_ratio=ratio, variance_time_ratio=ratio * cost)
        print({k: v for k, v in row.items() if isinstance(v, float)}, row["gpu_ms_per_spp"]["median_ms"], flush=True)
        if args.check_sigma and abs(row["delta_y"]) > args.check_sigma * row["delta_se"]:
            failed.append(mode)
    report["failed_mean_checks"] = failed
    (args.out / "report.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False), encoding="utf-8")
    write_html(args, report)
    print(args.out / "index.html")
    if failed:
        raise SystemExit(f"Paired brightness difference above {args.check_sigma:g} standard errors for {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--spp", type=int, default=96, help="Frames per seed")
    parser.add_argument("--seed", type=int, nargs="+", default=[SEED])
    parser.add_argument("--size", type=float, default=1.)
    parser.add_argument("--env-scale", type=float, default=0.)
    parser.add_argument("--lattice-mode", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--frames", type=int, default=11, help="Separate GPU timing frames")
    parser.add_argument("--check-sigma", type=float, help="Fail when the paired difference exceeds this many standard errors")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.width < 1 or min(args.warmup, args.frames) < 1 or args.spp < 2:
        parser.error("Expected positive width, warmup and frames and at least two samples")
    if not 0 < args.size < np.inf or not 0 <= args.env_scale < np.inf:
        parser.error("Expected finite positive size and finite nonnegative environment scale")
    if args.check_sigma is not None and not 0 < args.check_sigma < np.inf:
        parser.error("Expected a finite positive threshold")
    seeds = sorted(args.seed)
    if seeds[0] < 0 or seeds[-1] + args.spp > 2**32 or any(b-a < args.spp for a, b in zip(seeds, seeds[1:])):
        parser.error("Frame seed ranges [seed, seed+spp) must be disjoint and fit uint32")
    if not args.out:
        tag = f"Dragon-{args.width}-{args.spp}spp-m{args.lattice_mode}-q{args.size:g}-env{args.env_scale:g}"
        args.out = ROOT / "build/FCC/MirrorGradient" / (tag + "-" + "-".join(map(str, args.seed)))
    run(args)
