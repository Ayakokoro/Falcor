"""Compare integral and delta tracking on the same Dragon Macrofacet field.

Run from the repository root with the Falcor Release Python environment.
    python -B Scene/TungstenGPIS/ValidateMacrofacetTracking.py --width 128 --spp 128
"""
import argparse
import json
from pathlib import Path

import numpy as np

from AnalyzeMacrofacetLOD import cross_mse
from DenoiseReport import display, png
from ValidateMacrofacet import NAME, ROOT, SEED, graph_for, measure
from ValidateMacrofacetLOD import ASSETS, METHODS


OUT = ROOT / "build/TungstenGPIS/macrofacet-tracking" / NAME
MODES = ("integral", "delta")


def capture(app, graph, gp, cfg, stage, mode):
    primary = stage == "primary"
    settings = dict(tracking=mode, sdfPrimaryAlbedo=primary, sdfPrimaryDistance=primary,
                    sdfGroundEnabled=not primary, phase=cfg["phase"], tabulatedOctree=True,
                    tabulatedOctreeSigma=cfg["octree_sigma"], maxBounces=cfg["max_bounces"])
    gp.set_properties(settings)
    props = gp.properties
    if any(props[k] != v for k, v in settings.items()) or Path(props["sdfFile"]).resolve() != Path(cfg["asset"]):
        raise RuntimeError(f"Unexpected renderer settings for {stage} {mode}")
    ms = measure(app, gp, cfg["frames"])
    print(f"{stage} {mode}: {ms:.3f} ms GPU", flush=True)

    h, w = cfg["height"], cfg["width"]
    per_batch = cfg["spp"] // cfg["batches"]
    batches = np.empty((cfg["batches"], h, w, 5 if primary else 4), np.float32)
    for chunk, seed in zip(batches, cfg["seeds"]):
        gp.set_properties({"seed": seed})
        for _ in range(per_batch):
            app.frame()
        rgba = graph.get_output("Color.output").to_numpy().reshape(h, w, 4)
        chunk[..., :3] = rgba[..., :3]
        chunk[..., 3] = graph.get_output("Mask.output").to_numpy().reshape(h, w, 4)[..., 0]
        if primary:
            # Shader alpha is distance on hits and -1 on misses. Restore the
            # sum of hit distances divided by the total number of samples.
            chunk[..., 4] = rgba[..., 3] + (1. - chunk[..., 3])
    cov = batches[..., 3]
    if (not np.isfinite(batches).all() or cov.min() < 0 or cov.max() > 1 or not .05 < cov.mean() < .55
            or np.array_equal(cov[0], cov[-1]) or batches[..., :3].max() <= 0):
        raise ValueError(f"Empty, non-finite or repeated batches for {stage} {mode}")
    if not np.allclose(cov * per_batch, np.rint(cov * per_batch), atol=1.e-4, rtol=0):
        raise ValueError(f"Accumulation did not reset for {stage} {mode}")
    if primary and (batches[..., 4].min() < -1.e-5 or batches[..., 4].max() <= 0):
        raise ValueError(f"Invalid primary distances for {mode}")
    return batches, ms


def paired(a, b, weights=None):
    """Difference of means or ratios of means, with leave-one-batch-out SE."""
    if weights is None:
        weights = np.ones_like(a), np.ones_like(b)
    def estimate(x, w):
        return x.sum() / w.sum(), (x.sum() - x) / (w.sum() - w)
    x, x_loo = estimate(a, weights[0])
    y, y_loo = estimate(b, weights[1])
    return dict(integral=float(x), delta=float(y), difference=float(y - x),
                se=float(np.std(y_loo - x_loo) * np.sqrt(len(a) - 1)))


def analyze(stage, data, ms, out):
    # Build scalar and spatial comparisons from independent *paired* batches.
    a, b = (data[k].astype(np.float64) for k in MODES)
    ma, mb = a.mean(axis=(1, 2)), b.mean(axis=(1, 2))
    masks = ma[:, 3], mb[:, 3]
    metrics = dict(gpu_ms=ms, speedup=ms["integral"] / ms["delta"], coverage=paired(*masks),
                   **cross_mse(b[..., 3] - a[..., 3], "coverage"))
    # Compare noise at fixed spp separately from changes of the mean. Use
    # coverage for primary rays and untonemapped RGB for full lighting.
    channels = 3 if stage == "primary" else slice(0, 3)
    metrics["batch_variance"] = {
        mode: float(np.var(img[..., channels], axis=0, ddof=1).mean())
        for mode, img in zip(MODES, (a, b))
    }
    if stage == "primary":
        metrics["hit_distance"] = paired(ma[:, 4], mb[:, 4], masks)
        images = [np.repeat(d[..., 3].mean(axis=0)[..., None], 3, axis=2) for d in (a, b)]
    else:
        y = [.2126, .7152, .0722]
        metrics["luminance"] = paired(ma[:, :3] @ y, mb[:, :3] @ y)
        metrics.update(cross_mse(b[..., :3] - a[..., :3], "hdr"))
        images = [display(d[..., :3].mean(axis=0)) for d in (a, b)]
        metrics["display_mae"] = float(np.abs(images[0] - images[1]).mean())
    for mode, image in zip(MODES, images):
        png(image, out / f"{stage}-{mode}.png")
    png(4 * np.abs(images[0] - images[1]), out / f"{stage}-difference.png")
    return metrics


def report(out, cfg, results):
    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Dragon · Macrofacet 追踪对照</title>
<style>body{max-width:1080px;margin:3em auto;padding:0 1em;background:#f7f9f9;color:#153442;
font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}h2,a{color:#07685f}
table{width:100%;border-collapse:collapse;table-layout:fixed}td,th{padding:.55em;border-bottom:1px solid #cdd;
text-align:right}th:first-child,td:first-child{text-align:left}img{width:100%}p{color:#425c67}</style>
<h1>Dragon · Macrofacet 追踪对照</h1>""",
            f"<p>{cfg['tag']} · {cfg['phase']} · {cfg['width']} × {cfg['height']} · 每像素 {cfg['spp']} 个样本，"
            f"{cfg['batches']} 个配对批次，八叉树 {cfg['octree_sigma']:g}σ。"
            f"预热 5 帧后单独统计 {cfg['frames']} 帧的 GPIS 通道 GPU 中位耗时，每帧每像素 1 个样本。"
            "不含加载、建树、消光率上界预计算、编译、累积和读回。"
            "Delta 模式的太阳阴影用 Ratio Tracking，上界过松的块使用逐格积分。</p>"]
    for stage, result in results.items():
        primary = stage == "primary"
        title = "首碰覆盖率" if primary else "完整光照"
        ms = result["gpu_ms"]
        html.append(f"<h2>{title} · 积分耗时 / Delta 耗时 = {result['speedup']:.3f} 倍</h2>"
                    "<table><tr><th>光学厚度积分</th><th>Delta Tracking</th><th>绝对差 × 4</th></tr><tr>")
        for mode in (*MODES, "difference"):
            html.append(f'<td><img src="{stage}-{mode}.png" alt="{title} {mode}"></td>')
        html.append("</tr></table><table><tr><th>指标</th><th>积分</th><th>Delta</th>"
                    "<th>Delta 减积分</th><th>配对标准误</th></tr>"
                    f"<tr><td>GPU 耗时 (ms)</td><td>{ms['integral']:.3f}</td><td>{ms['delta']:.3f}</td>"
                    f"<td>{ms['delta'] - ms['integral']:+.3f}</td><td>—</td></tr>")
        for key, label in (("coverage", "覆盖率"), ("hit_distance", "命中平均距离"), ("luminance", "线性平均亮度")):
            if key in result:
                v = result[key]
                html.append(f"<tr><td>{label}</td><td>{v['integral']:.6f}</td><td>{v['delta']:.6f}</td>"
                            f"<td>{v['difference']:+.6g}</td><td>{v['se']:.4g}</td></tr>")
        key = "coverage" if primary else "hdr"
        metric = "首碰概率" if primary else "线性 RGB"
        v = result["batch_variance"]
        html.append(f"</table><p>每批 {cfg['spp']//cfg['batches']} spp 的{metric}平均像素方差为"
                    f"积分 {v['integral']:.5g}，Delta {v['delta']:.5g}。"
                    f"逐像素差异经采样方差校正后，均方误差为 {result[key+'_mse']:.5g}，"
                    f"标准误为 {result[key+'_mse_se']:.4g}。</p>")
    html.append("""<p>首碰测试关闭地面，距离只对命中求平均。完整光照包含地面，覆盖率只统计龙身。
视图和绝对差含有限采样噪声。两种方法共享相机种子，路径内随机数的用法可不同。
线性 RGB 的方差会受少量极亮样本影响。逐像素均方误差使用不同批次间的交叉乘积，标准误逐批留一估计。负估计是采样波动，不能解释为负的真实误差。
两种追踪器互为对照，没有独立真值。<a href="metrics.json">详细数据与配置</a></p></html>""")
    (out / "report.html").write_text("\n".join(html), encoding="utf-8")


def run(args):
    import falcor as f

    tag = f"L{args.level}-{args.method}" if args.level else "L0"
    path = ASSETS / (tag + ".gpis") if args.level else ROOT / "Scene" / NAME / (NAME + ".gpis")
    out = args.output or OUT / f"{args.phase}-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(scene=NAME, asset=str(path.resolve(strict=True)), tag=tag, phase=args.phase, width=args.width,
               height=args.width // 2, spp=args.spp, batches=args.batches, frames=args.frames, octree_sigma=3.,
               max_bounces=20, seeds=[SEED + i * (args.spp // args.batches) for i in range(args.batches)])
    app = f.Testbed(width=cfg["width"], height=cfg["height"], create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph, gp = graph_for(app, args.phase)
    if args.level:
        gp.set_properties({"sdfFile": cfg["asset"]})
    results = {}
    for stage in (("primary",) if args.primary_only else ("primary", "lit")):
        data, ms = {}, {}
        for mode in MODES:
            data[mode], ms[mode] = capture(app, graph, gp, cfg, stage, mode)
        np.savez(out / (stage + ".npz"), config=json.dumps(cfg), **data)
        result = results[stage] = analyze(stage, data, ms, out)
        print(stage, result, flush=True)
        (out / "metrics.json").write_text(json.dumps(dict(config=cfg, **results), indent=2, allow_nan=False), encoding="utf-8")
        report(out, cfg, results)
    print(out / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("ggx", "conductor"), default="ggx")
    parser.add_argument("--level", type=int, choices=range(5), default=0)
    parser.add_argument("--method", choices=METHODS, default="project")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--spp", "--samples", type=int, default=128)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if (opts.width < 16 or opts.width % 2 or opts.frames < 2 or opts.batches < 3 or
            opts.spp < opts.batches or opts.spp % opts.batches):
        parser.error("Use even width >= 16, >= 2 timing frames and at least 3 equal nonempty batches.")
    run(opts)
