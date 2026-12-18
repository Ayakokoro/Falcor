"""Compare the stationary mean lookup against the Rice mapping in Sunrise.

Run after rendering pt/{pilot,depth}.npy and any available candidate folders.
First-hit arrays are [sample, height, width]. Negative depths are misses.
The PT pilot, measured PT paths and GPIS paths must use disjoint sample streams.
The two GPIS lighting estimates use matching seeds across independent batches.
"""
import argparse
import base64
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TungstenGPIS"))
from DenoiseReport import png

ROOT = Path(__file__).resolve().parents[2] / "build/sunrise/stationary-lut"
CASES = (("regular", "预解码 · 3σ 八叉树与 6σ 跳跃"), ("density", "密度先插值 · 求根复核 · 无树"),
         ("predecoded", "对照 A · 预解码 · 无树"), ("raw", "对照 B · 密度先插值 · 无复核 · 无树"))
LENGTHS = (("052", ".052"), ("0065", ".0065"))
COLORS = {"pt": "#172d42", "rice": "#bc561d", "lut": "#00776a"}


def depth(path, shape=None):
    d = np.load(path, mmap_mode="r")
    if d.ndim != 3 or len(d) < 2 or not np.isfinite(d).all() or (shape and d.shape[1:] != shape):
        raise ValueError(f"Invalid depth samples in {path}")
    return d


def pair_sum(x):
    """Sum |x_i - x_j| for i < j within each pixel, using sorted coefficients."""
    n = x.shape[1]
    return np.einsum("ij,j->i", np.sort(x, axis=1), 2.*np.arange(n) - n + 1., dtype=np.float64)


def integrated_error(x, y, yy=None):
    """Return raw and noise-corrected squared CDF errors per pixel on [0,1].

    For independent draws, integral (F-G)^2 = E|X-Y| - E|X-X'|/2 - E|Y-Y'|/2.
    Exclude the diagonal in each within-sample estimate to remove sampling noise.
    The two distributions can have different sample counts.
    """
    n, m = x.shape[1], y.shape[1]
    xx = pair_sum(x)
    if yy is None:
        yy = pair_sum(y)
    xy = np.empty(len(x))
    for start in range(0, len(x), 512):
        part = slice(start, start+512)
        xy[part] = pair_sum(np.concatenate((x[part], y[part]), axis=1))
    xy = (xy - xx - yy) / (n*m)
    return np.maximum(0., xy - xx/(n*n) - yy/(m*m)), xy - xx/(n*(n-1)) - yy/(m*(m-1))


def describe(d, roi, partial, grid):
    """Calculate the empirical CDF before conditioning the distance on hitting."""
    # One contiguous row per pixel. Keep misses outside all finite thresholds.
    x = np.ascontiguousarray(d[:, roi].T)
    miss = x < 0.
    hit_t = x.sum(where=~miss, dtype=np.float64) / max(1, np.count_nonzero(~miss))
    x[miss] = np.inf
    n = len(d)
    cdf = np.empty((len(x), len(grid)))
    for start in range(0, len(x), 512):
        rows = x[start:start+512]
        stride = len(grid) + 1
        bins = np.searchsorted(grid, rows)
        bins += np.arange(len(rows))[:, None]*stride
        hist = np.bincount(bins.ravel(), minlength=len(rows)*stride).reshape(-1, stride)
        cdf[start:start+len(rows)] = hist[:, :-1].cumsum(1) / n
    # Clipping only affects the integrated score. Keep the true escape mass separate.
    x -= grid[0]
    x /= grid[-1] - grid[0]
    np.clip(x, 0., 1., out=x)
    return dict(x=x, cdf=cdf, T=miss.mean(1), depth=float(hit_t), partialT=miss[partial].mean(0))


def compare(tag, a, ref):
    n, m = a["x"].shape[1], ref["x"].shape[1]
    cdf_delta = a["cdf"] - ref["cdf"]
    err = a["T"] - ref["T"]
    # At each threshold, Fhat * (1 - Fhat) / (N - 1) estimates Var(Fhat).
    def corrected(key):
        x, y = a[key], ref[key]
        return ((x-y)**2 - x*(1.-x)/(n-1) - y*(1.-y)/(m-1)).mean()
    raw, mse = integrated_error(a["x"], ref["x"], ref["pair_sum"])
    def rmse(value):
        return float(100.*np.sqrt(value)) if value >= 0 else None
    return dict(case=tag, spp=n, cdf_raw_rmse_pp=rmse(raw.mean()), cdf_mse_pp2=float(mse.mean()*1e4),
                cdf_rmse_pp=rmse(mse.mean()), cdf81_rmse_pp=rmse(corrected("cdf")),
                pooled_cdf_max_pp=float(100.*np.abs(cdf_delta.mean(0)).max()),
                T=float(a["T"].mean()), T_bias_pp=float(100.*err.mean()), T_rmse_pp=rmse(corrected("T")),
                partial_T=float(a["partialT"].mean()),
                partial_bias_pp=float(100.*(a["partialT"].mean()-ref["partialT"].mean())),
                hit_depth=a["depth"], hit_depth_bias=a["depth"]-ref["depth"],
                light_batches=None, mean_Y=None, Y_change_pct=None, Y_ci95_half_pct=None)


def lighting(path, roi):
    rgb = np.load(path, mmap_mode="r")
    if rgb.ndim != 4 or rgb.shape[1:] != (*roi.shape, 3) or len(rgb) < 2 or not np.isfinite(rgb).all():
        raise ValueError(f"Invalid lighting batches in {path}")
    batches = rgb[:, roi].mean(1, dtype=np.float64) @ [.2126, .7152, .0722]
    # Heji Hable display curve. The reported luminance uses linear RGB.
    x = np.maximum(rgb.mean(0, dtype=np.float64)-.004, 0.)
    y = ((x*(6.2*x+.5))/(x*(6.2*x+1.7)+.06))**2.2
    encoded = png(np.where(y < .0031308, 12.92*y, 1.055*y**(1/2.4)-.055))
    return batches, encoded


def paired_brightness(values, baseline):
    if len(values) != len(baseline) or baseline.mean() <= 0.:
        raise ValueError("Expected matching light batches and positive Rice luminance")
    ratio = values.mean()/baseline.mean()
    residual = (values-ratio*baseline)/baseline.mean()
    half = t.ppf(.975, len(values)-1)*residual.std(ddof=1)/np.sqrt(len(values))
    return float(100.*(ratio-1)), float(100.*half)


def analyze(folder):
    pilot = depth(folder / "pt/pilot.npy")
    p = (pilot >= 0.).mean(0)
    roi = p > 0.
    partial = (p[roi] > .05) & (p[roi] < .95)
    if not partial.any():
        raise ValueError("No partially transparent cloud in the independent PT pilot")
    lo = np.floor(pilot[pilot >= 0.].min())
    hi = max(lo+1., np.ceil(pilot.max()))
    grid = np.linspace(float(lo), float(hi), 81)
    pt = depth(folder / "pt/depth.npy", roi.shape)
    ref = describe(pt, roi, partial, grid)
    ref["pair_sum"] = pair_sum(ref["x"])
    meta = dict(width=roi.shape[1], height=roi.shape[0], pilot_spp=len(pilot), roi=int(roi.sum()),
                partial=int(partial.sum()), interval=[float(lo), float(hi)], grid=grid.tolist(),
                ref=dict(spp=len(pt), T=float(ref["T"].mean()), partial_T=float(ref["partialT"].mean()),
                         hit_depth=ref["depth"]), rows=[], curves={"pt": ref["cdf"].mean(0).tolist()})
    images = {}
    for case, _ in CASES:
        for length, _ in LENGTHS:
            baseline = None
            for method in ("rice", "lut"):
                tag = f"{case}-{length}-{method}"
                root = folder / tag
                if not (root / "depth.npy").exists():
                    continue
                candidate = describe(depth(root / "depth.npy", roi.shape), roi, partial, grid)
                row = compare(tag, candidate, ref)
                if (root / "rgb.npy").exists():
                    y, images[tag] = lighting(root / "rgb.npy", roi)
                    row.update(light_batches=len(y), mean_Y=float(y.mean()))
                    if method == "rice":
                        baseline = y
                    elif baseline is not None:
                        row["Y_change_pct"], row["Y_ci95_half_pct"] = paired_brightness(y, baseline)
                meta["curves"][tag] = candidate["cdf"].mean(0).tolist()
                meta["rows"].append(row)
                print(tag, "CDF RMSE (pp)", row["cdf_rmse_pp"], "edge T bias (pp)", row["partial_bias_pp"],
                      "Y change (%)", row["Y_change_pct"])
                del candidate
    if not meta["rows"]:
        raise ValueError("No Rice or LUT depth captures found")
    return meta, images


def plot(grid, curves, error=False):
    ref = curves["pt"]
    series = {k: 100.*(v - ref) if error else 100.*v for k, v in curves.items()}
    limit = max(max(np.max(np.abs(a)) for a in series.values()), .01)
    lo, hi = (-limit, limit) if error else (0., 100.)
    x = 58. + 400.*(grid-grid[0])/(grid[-1]-grid[0])
    y = lambda a: 196. - 178.*(a-lo)/(hi-lo)
    label = "相对 PT 的云区平均 CDF 差（百分点）" if error else "云区平均首碰 CDF（%）"
    lines = [f'<figure>{label}<svg viewBox="0 0 484 248" role="img" aria-label="{label}">']
    for v in np.linspace(lo, hi, 5):
        lines.append(f'<path stroke="#d6dfe2" d="M58 {y(v)}h400"/><text x="50" y="{y(v)+5}" text-anchor="end">{v:.3g}</text>')
    for i in range(0, len(grid), 16):
        lines.append(f'<text x="{x[i]}" y="217" text-anchor="middle">{grid[i]:.3g}</text>')
    for method, values in series.items():
        pts = " ".join(f"{u:.1f},{v:.2f}" for u, v in zip(x, y(values)))
        dash = 'stroke-dasharray="5 4"' if method == "pt" else ""
        lines.append(f'<polyline points="{pts}" stroke="{COLORS[method]}" {dash} stroke-width="2.2" fill="none"/>')
    return "".join(lines) + '<text x="258" y="242" text-anchor="middle">距相机的世界距离</text></svg></figure>'


def homogeneous(folder):
    path = folder / "validation.json"
    if not path.exists():
        return ""
    data = json.loads(path.read_text(encoding="utf8"))
    rows = data["nodes"]
    a, b = np.array([(r["riceRmse"], r["fittedRmse"]) for r in rows]).T * 100.
    rms = lambda x: np.sqrt(np.mean(x**2))
    html = [f'<h2>独立平稳场验证</h2><p>对 {len(rows)} 个表项等权，在光学厚度 0 至 {data["opticalDepthMax"]:g} '
            f'内对比指数透射率。Rice 和 LUT 的整体曲线 RMSE 分别为 <b>{rms(a):.3f}</b> 和 <b>{rms(b):.3f}</b> 个百分点。'
            f'{(b<a).sum()} 项改善，{(b>a).sum()} 项退化，{(b==a).sum()} 项持平。'
            '下表为额外测试的非表节点。训练和验证采用独立的一维高斯轨迹，起点以场值为正为条件。</p>',
            '<div class="scroll"><table><tr><th>密度 ρ</th><th>ℓ</th><th>λℓ</th><th>Rice 均值 μ/σ</th>'
            '<th>LUT 均值 μ/σ</th><th>Rice RMSE</th><th>LUT RMSE</th></tr>']
    for r in data["examples"]:
        html.append(f'<tr><td>{r["rho"]:g}</td><td>{r["ell"]:g}</td><td>{r["alpha"]:.5f}</td>'
                    f'<td>{r["rice"]:.4f}</td><td>{r["fitted"]:.4f}</td>'
                    f'<td>{100*r["riceRmse"]:.3f}</td><td>{100*r["fittedRmse"]:.3f}</td></tr>')
    html.append('</table></div><p>均匀介质按光学厚度积分，云海按世界距离积分，两组 RMSE 应分别比较。'
                '云海逐点应用同一张表，仍使用空间变化的均值、振幅和相关长度。</p>')
    return "".join(html)


def overview(rows, folder):
    html = ['<h2>首碰曲线误差汇总</h2><div class="scroll"><table><tr><th>路径</th><th>ℓ</th>'
            '<th>Rice RMSE</th><th>LUT RMSE</th><th>Rice 半透明区偏差</th><th>LUT 半透明区偏差</th></tr>']
    for length, ell in LENGTHS:
        for case, label in CASES:
            pair = [rows.get(f"{case}-{length}-{m}") for m in ("rice", "lut")]
            if not all(pair):
                continue
            fields = ["未分辨" if r["cdf_rmse_pp"] is None else f'{r["cdf_rmse_pp"]:.3f}' for r in pair]
            fields.extend(f'{r["partial_bias_pp"]:+.3f}' for r in pair)
            html.append(f'<tr><td>{label}</td><td>0{ell}</td>' + ''.join(f'<td>{x}</td>' for x in fields) + '</tr>')
    html.append('</table></div><p>汇总使用扣除采样方差的 RMSE。对照 A 与 B 单独改变插值顺序。'
                '将 B 与密度先插值的复核组比较，可看出求根复核的影响。</p>')
    paths = [folder / f"sunrise-{m}.png" for m in ("rice", "lut")]
    if all(p.exists() for p in paths):
        html.append('<h2>山云混合场景 · 预解码</h2><p>以下为完整光照预览，表内统计只用纯云。</p><div class="grid">')
        for label, path in zip(("Rice", "平稳 LUT"), paths):
            payload = base64.b64encode(path.read_bytes()).decode("ascii")
            html.append(f'<figure>{label}<img alt="{label} 山云混合" src="data:image/png;base64,{payload}"></figure>')
        html.append('</div>')
    return "".join(html)


def report(meta, images, folder=ROOT):
    grid = np.array(meta["grid"])
    ref = meta["ref"]
    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Sunrise · 平稳首碰分布 LUT</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{max-width:1150px;margin:2em auto;padding:0 3%;font:16px/1.7 system-ui,sans-serif;color:#172d42;background:#f8fafb}
h1{font-size:26px}h2{font-size:20px;margin:22px 0 6px}p,figure{margin:8px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;background:white;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid #dce6e8;text-align:right}th{background:#e7eff3}
img,svg{display:block;width:100%;margin-top:6px}svg{font-size:14px;fill:#334f5c}small{color:#48616d}
@media(max-width:720px){.grid{grid-template-columns:1fr}}
</style><h1>Sunrise · 平稳首碰分布 LUT</h1>""",
            f'<p>{meta["width"]} × {meta["height"]}。参考采用同一粗密度 Clipmap 的体积路径追踪（PT），{ref["spp"]} spp。'
            f'云区的参考透射率 {ref["T"]:.3%}，半透明区 {ref["partial_T"]:.3%}。参考命中均距 {ref["hit_depth"]:.4f}。</p>',
            '<p>表内透射率和 CDF 的误差以百分点计。正偏差表示透射率更高或命中位置更远。'
            'CDF 误差对每个像素的整条首碰曲线积分，曲线图显示云区平均值，可能抵消不同像素的误差。</p>',
            '<b>┄ PT</b>　<b style="color:#bc561d">━ Rice</b>　<b style="color:#00776a">━ 平稳 LUT</b>']
    rows = {r["case"]: r for r in meta["rows"]}
    html.insert(-1, overview(rows, folder))
    for case, name in CASES:
        for length, ell in LENGTHS:
            keys = {m: f"{case}-{length}-{m}" for m in ("rice", "lut") if f"{case}-{length}-{m}" in rows}
            if not keys:
                continue
            html.append(f'<h2>{name}　ℓ = 0{ell}</h2><div class="scroll"><table><tr><th>映射</th><th>spp</th>'
                        '<th>CDF RMSE 原始</th><th>扣噪后</th><th>平均曲线最大绝对差</th><th>透射率偏差</th>'
                        '<th>半透明区偏差</th><th>命中均距偏差</th></tr>')
            curves = {"pt": np.array(meta["curves"]["pt"])}
            figures = []
            for m, key in keys.items():
                row = rows[key]
                curves[m] = np.array(meta["curves"][key])
                corrected = row["cdf_rmse_pp"]
                value = "未分辨" if corrected is None else f"{corrected:.3f}"
                label = "Rice" if m == "rice" else "平稳 LUT"
                html.append(f'<tr><td style="color:{COLORS[m]}">{label}</td><td>{row["spp"]}</td>'
                            f'<td>{row["cdf_raw_rmse_pp"]:.3f}</td><td><b>{value}</b></td>'
                            f'<td>{row["pooled_cdf_max_pp"]:.3f}</td><td>{row["T_bias_pp"]:+.3f}</td>'
                            f'<td>{row["partial_bias_pp"]:+.3f}</td><td>{row["hit_depth_bias"]:+.4f}</td></tr>')
                if key in images:
                    figures.append(f'<figure>{label} · 云区平均线性亮度 {row["mean_Y"]:.5f}'
                                   f'<img alt="{label} 完整光照" src="data:image/png;base64,{images[key]}"></figure>')
            html.append('</table></div><div class="grid">' + plot(grid, curves) + plot(grid, curves, True) + '</div>')
            if figures:
                html.append('<div class="grid">' + "".join(figures) + '</div>')
            if "lut" in keys:
                r = rows[keys["lut"]]
                if r["Y_change_pct"] is not None:
                    html.append(f'<p>相对 Rice，平稳 LUT 的云区平均线性亮度变化为 {r["Y_change_pct"]:+.3f}% '
                                f'± {r["Y_ci95_half_pct"]:.3f}%（{r["light_batches"]} 个配对批次，近似 95% 置信区间）。</p>')
    html.append(homogeneous(folder))
    html.append(f"""<h2>云海统计口径</h2>
<p>用 PT 独立先导 {meta['pilot_spp']} 帧固定云区（至少一次命中，{meta['roi']} 像素）和半透明区（命中率介于 5% 与 95%，{meta['partial']} 像素）。
透射率是整条相机射线未命中的概率。首碰累计概率 F(t) 按全部射线统计，未命中视为无限远。只有命中均距以命中为条件。</p>
<p>先导命中距离向外取整得到 [{grid[0]:g}, {grid[-1]:g}]。逐像素积分 F(t) 与 PT 参考之差的平方，除以区间长度 {grid[-1]-grid[0]:g}，再在云区取均值并开方。积分使用经验阶梯函数的全部跳点。裁剪到两端的样本只影响区间内积分，终点透射率单独统计。</p>
<p>原始误差包含采样方差。扣噪时利用两组独立抽样的平均绝对距离，减去各组内部两两距离均值的一半，排除自身配对。负的平方差估计保留在数据文件中，表中标为“未分辨”。图形与平均曲线最大差使用 81 个等距采样点。</p>
<p>亮度只在同一相关长度、同一渲染路径下比较两种映射。相机首碰实验没有测量 Renewal+ 反弹射线的条件首碰分布。</p></html>""")
    return "\n".join(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    folder = parser.parse_args().folder
    results, images = analyze(folder)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    with (folder / "metrics.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results["rows"][0]))
        writer.writeheader()
        writer.writerows(results["rows"])
    (folder / "report.html").write_text(report(results, images, folder), encoding="utf8")
