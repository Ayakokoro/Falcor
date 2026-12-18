"""Compare the spatial cloud GPU's shared and separate lattice spacings.

The old experiment supplies only the PT captures and offline probe baselines.
All timings and model-vs-model comparisons use the new experiment's captures.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

import AnalyzeSpatialCloud as spatial

SOURCE = spatial.ROOT
ROOT = SOURCE.parent / "spatial-spacing"
LABELS = {"single": "单核", "shared": "双核 · 共用格距", "separate": "双核 · 独立格距",
          "cached": "独立格距 + 缓存", "cached_fit": "缓存 + 重新拟合"}


class Captures:
    """Read-only directory view to reuse the PT arrays without duplicating them."""
    def __init__(self, root, source):
        self.root = root
        self.pt = source / "pt"

    def __truediv__(self, name):
        return self.pt if name == "pt" else self.root / name

    def iterdir(self):
        return (self.root / name for name in LABELS)


def probe(name, folder, source):
    case = {"single": "single_joint", "cached_fit": "pair_joint_cached"}.get(name, "pair_joint")
    path = source/"probe.csv" if name in ("single","shared") else folder/f"probe_{name}.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig",newline="") as stream:
        hits = [dict(row) for row in csv.DictReader(stream) if row["model"] == case]
    if len(hits) != 1:
        raise ValueError(f"Expected one row for {case} in {path}")
    row = hits[0]
    return {k:float(row[k]) for k in ("draws","pairs","D_ref_pp","D_pp","D_rmse_pp",
                                       "D_forward_pp","D_reverse_pp")}


def normalized(d, roi, limits):
    x = np.ascontiguousarray(d[:, roi].T, dtype=np.float64)
    x[x < 0.] = limits[1]
    return ((x-limits[0])/(limits[1]-limits[0])).clip(0.,1.)


def paired_error(raw, diag, count, mask=None):
    """Estimate squared population error without treating shared seeds as independent.

    raw = integral of the squared mean indicator difference, diag = mean
    integral of the squared indicator difference of each common-index pair.
    Removing the diagonal leaves an unbiased independent-pairs estimate.
    """
    if mask is not None:
        raw, diag = raw[mask], diag[mask]
    if not len(raw):
        return None, None, None
    corrected = (count*raw.mean()-diag.mean())/(count-1)
    return (float(100.*np.sqrt(raw.mean())), float(1.e4*corrected),
            float(100.*np.sqrt(corrected)) if corrected >= 0 else None)


def vs_shared(directory, shared, roi, partial, interval, pictures):
    d = spatial.read_depth(directory/"depth.npy", roi.shape)
    n = min(len(d),len(shared))
    # Deltas are always candidate minus shared, with matching frame numbers.
    x, y = normalized(d[:n],roi,interval), normalized(shared[:n],roi,interval)
    if directory.name == "shared":
        raw = np.zeros(len(x))
    else:
        raw, _ = spatial.stats.integrated_error(x,y)
    # A single pair of step functions differs on the interval between the depths.
    diag = np.mean(np.abs(x-y), axis=1)
    h = (d[:n] < 0.).astype(np.int8) - (shared[:n] < 0.)
    tdiff = h.mean(0)
    pixel = h[:,roi]
    frame_mean = pixel.mean(1)
    result = dict(paired_spp=n, T_vs_shared_pp=100.*float(frame_mean.mean()),
                  T_vs_shared_ci95_half_pp=float(100.*t.ppf(.975,n-1)*frame_mean.std(ddof=1)/np.sqrt(n)),
                  partial_T_vs_shared_pp=100.*float(tdiff[roi][partial].mean()) if partial.any() else None)
    for label, rms, diagonal in [("cdf",raw,diag), ("T",tdiff[roi]**2,np.mean(np.abs(pixel),0))]:
        for prefix, mask in (("",None),("partial_",partial)):
            stem = f"{prefix}{label}_vs_shared"
            result[stem+"_raw_rmse_pp"], result[stem+"_mse_pp2"], result[stem+"_rmse_pp"] = (
                paired_error(rms,diagonal,n,mask))
    # The shared-vs-shared maps are a useful zero check, suppressed in the HTML.
    pictures["relative_T"] = spatial.signed_map(tdiff*5.)
    return result


def analyze(folder, source):
    for name in ("single","shared","separate","cached"):
        if not (folder/name/"depth.npy").exists():
            raise FileNotFoundError(folder/name/"depth.npy")
    spatial.LABELS = dict(pt="原始 VDB · PT", **LABELS)
    captures = Captures(folder,source)
    meta, images = spatial.analyze(captures)
    rows = meta["rows"]
    base = next(row for row in rows if row["case"]=="shared")
    shared = spatial.read_depth(folder/"shared/depth.npy")
    # Frozen parameters and matching coefficient indices isolate interpolation
    # error here. The shared lattice has a different long coefficient basis.
    direct = spatial.read_depth(folder/"separate/depth.npy", shared.shape[1:])
    cache = spatial.read_depth(folder/"cached/depth.npy", shared.shape[1:])
    n = min(len(direct),len(cache))
    direct, cache = direct[:n],cache[:n]
    both = (direct>=0)&(cache>=0)
    diffs = np.abs(direct[both]-cache[both])
    if len(diffs):
        meta["paired_hits"] = dict(rays=direct.size, both=int(both.sum()),
                                   different=int(np.count_nonzero((direct<0)!=(cache<0))),
                                   median=float(np.median(diffs)), p99=float(np.quantile(diffs,.99)),
                                   maximum=float(diffs.max()))
    large = []
    for name in ("single","shared","separate","cached"):
        directory = folder/"larger"/name
        if not (directory/"timings.json").exists():
            break
        run = json.loads((directory/"timings.json").read_text(encoding="utf8"))
        large.append(dict(case=name,**run))
    if len(large)==4 and len({(r["width"],r["height"],r["samples"],r.get("lit_spp")) for r in large})==1:
        for r in large:
            r["speedup"] = large[1]["primary_ms"]/r["primary_ms"]
            if r.get("lit_ms") and large[1].get("lit_ms"):
                r["lit_speedup"] = large[1]["lit_ms"]/r["lit_ms"]
        meta["larger"] = large
    p = (spatial.read_depth(source/"pt/pilot.npy") >= 0.).mean(0)
    roi = p > 0.
    partial = (p[roi]>.05)&(p[roi]<.95)
    ref_y = spatial.lighting(folder/"shared/rgb.npy",roi)[0] if base["light_batches"] else None
    for row in rows:
        name = row["case"]
        row.update(vs_shared(folder/name, shared, roi, partial, meta["interval"], images[name]))
        for phase in ("primary","lit"):
            key = phase+"_ms"
            if row.get(key) and base.get(key):
                row[phase+"_speedup"] = base[key]/row[key]
                row[phase+"_time_change_pct"] = 100.*(row[key]/base[key]-1.)
        # spatial.analyze otherwise provides brightness relative to the single kernel.
        row.pop("Y_change_pct",None)
        if row["light_batches"]:
            row["lit_spp"] = 8*row["light_batches"]
            if ref_y is not None and ref_y.mean()>0.:
                y = spatial.lighting(folder/name/"rgb.npy",roi)[0]
                row["Y_vs_shared_pct"] = float(100.*(y.mean()/ref_y.mean()-1.))
                if len(y)==len(ref_y) and len(y)>1:
                    row["Y_vs_shared_ci95_half_pct"] = spatial.stats.paired_brightness(y,ref_y)[1]
        row.update(probe(name,folder,source))
    for row in rows:
        for key in ("cdf_rmse_pp","T_rmse_pp","D_rmse_pp"):
            if row.get(key) is not None and base.get(key) is not None:
                row[key[:-3]+"_change_pp"] = row[key]-base[key]
        print(row["case"], "CDF vs shared (pp)",row["cdf_vs_shared_rmse_pp"],
              "first-hit and lighting speedups",row.get("primary_speedup"),row.get("lit_speedup"))
    return meta, images


def report(meta, images):
    rows, ref = meta["rows"], meta["ref"]
    base = next(r for r in rows if r["case"] == "shared")
    table, figures = spatial.table, spatial.figures
    grid = np.asarray(meta["grid"])
    curves = {k:np.asarray(v) for k,v in meta["curves"].items()}
    colors = {r["case"]:spatial.COLORS[j] for j,r in enumerate(rows)}
    spatial.stats.COLORS.update(colors)
    style = spatial.STYLE.replace("跨体素云场对照","长短核格距对照")
    html = [style,'<small>SUNRISE　/　双尺度云的格距实验</small><h1>双尺度 GPIS 的长核采样与缓存</h1>',
            f'<p>{meta["width"]} × {meta["height"]}，同一相机、同一云海。比较基准为本轮重新计时的'
            '<strong>双核 · 共用格距</strong>。短核相关长度 0.021，长核相关长度 0.336。'
            '两种格距方案都在短格区间求解三次多项式。</p>',
            '<ul><li>共用格距用 0.0105 的同一间距放置两组独立系数。</li>'
            '<li>独立格距保持短格 0.0105，长格为 0.168。在每个短格端点评估长核卷积。</li>'
            '<li>缓存方案用长格两端的单位噪声值与导数构建 Hermite 三次曲线，供内部短格端点复用。</li></ul>',
            '<p>以上三种双核方案共用同一份空间场参数。单核另有独立的均值拟合。'
            +('“缓存 + 重新拟合”额外调整了场参数。' if "cached_fit" in curves else '')+'</p>',
            '<h2>同轮渲染计时</h2><p>单位为毫秒每帧，包含同步和读回。加速倍数为本轮共用格距耗时除以对应方案耗时。'
            '时间变化为对应耗时除以基准耗时再减一。单次测试会受到设备状态影响。</p>',
            table(rows,[("首碰 ms","primary_ms",".3f"),("首碰倍数","primary_speedup",".2f"),
                        ("首碰时间变化 %","primary_time_change_pct","+.1f"),("光照 ms","lit_ms",".3f"),
                        ("光照倍数","lit_speedup",".2f"),("光照时间变化 %","lit_time_change_pct","+.1f")])]
    if "larger" in meta:
        r = meta["larger"][0]
        html += [f'<h3>提高到 {r["width"]} × {r["height"]} 后的计时</h3>'
                 f'<p>首碰采集 {r["samples"]} 帧，完整光照采集 {r.get("lit_spp",0)} 帧，均为每帧 1 spp。这组只比较速度。</p>',
                 table(meta["larger"],[("首碰 ms","primary_ms",".3f"),("首碰倍数","speedup",".2f"),
                                       ("光照 ms","lit_ms",".3f"),("光照倍数","lit_speedup",".2f")])]
    if "paired_hits" in meta:
        hits = meta["paired_hits"]
        html += ['<h2>缓存对单条射线的影响</h2>',
                 f'<p>独立格距的直接卷积和缓存方案使用相同系数。在全图 {hits["rays"]:,} 条配对射线中，'
                 f'有 {hits["different"]:,} 条的命中或逃逸状态不同（{hits["different"]/hits["rays"]:.5%}）。'
                 f'两者都命中的 {hits["both"]:,} 条射线中，首碰距离绝对差的中位数为 {hits["median"]:.3g}，'
                 f'第 99 百分位为 {hits["p99"]:.3g}，最大值为 {hits["maximum"]:.3g} 世界单位。'
                 '少数接近相切的射线可能跳过较早的交点。共用格距下的长核系数位置不同，适合比较分布。</p>']
    html += [
            '<h2>改动格距后，首碰分布变化多大</h2>'
            '<p>本表直接比较同一像素的两种 GPIS 分布。首碰累计概率记为 CDF，整条射线的逃逸概率记为 T。单位均为百分点，'
            '差值按当前方案减去共用格距计算。偏差可能在正负像素间抵消，RMSE 衡量逐像素差异。</p>',
            table(rows,[("配对 spp","paired_spp","d"),("CDF RMSE<br>原始","cdf_vs_shared_raw_rmse_pp",".3f"),
                        ("CDF RMSE<br>扣噪后","cdf_vs_shared_rmse_pp",".3f"),("T RMSE","T_vs_shared_rmse_pp",".3f"),
                        ("T 偏差","T_vs_shared_pp","+.3f"),("T 偏差<br>95% 半宽","T_vs_shared_ci95_half_pp",".3f"),
                        ("半透明 T<br>偏差","partial_T_vs_shared_pp","+.3f"),
                        ("半透明 T<br>RMSE","partial_T_vs_shared_rmse_pp",".3f")]),
            '<h2>与细网格 PT 的差距</h2>'
            f'<p>所有方案使用同一份原始云密度 PT 参考，共 {ref["spp"]} spp。下表的变化量表示对应 RMSE 减去共用格距的 RMSE，'
            '负值代表更接近 PT。两种模型可能对 PT 有相似的误差，却在不同像素上表现不同。</p>',
            table([dict(case="pt",**ref),*rows],[("spp","spp","d"),("T","T",".3%"),
                  ("T 偏差","T_bias_pp","+.3f"),("T RMSE","T_rmse_pp",".3f"),
                  ("T RMSE<br>变化","T_rmse_change_pp","+.3f"),("CDF RMSE","cdf_rmse_pp",".3f"),
                  ("CDF RMSE<br>变化","cdf_rmse_change_pp","+.3f"),("半透明 T<br>偏差","partial_bias_pp","+.3f"),
                  ("半透明 CDF<br>RMSE","partial_cdf_rmse_pp",".3f")]),
            '<p class="legend"><b>┄ PT</b>　'+"　".join(f'<b style="color:{c}">━ {spatial.label(k)}</b>' for k,c in colors.items())+'</p>',
            '<div class="grid">'+spatial.stats.plot(grid,curves)+spatial.stats.plot(grid,curves,True)+'</div>']
    probe_rows = [r for r in rows if "D_pp" in r]
    if probe_rows:
        html += ['<h2>粗体素内部的两段相关性 · 离线探针</h2>'
                 '<p>在沿轴穿过一个粗体素的光束上测 D = T<sub>AB</sub> − T<sub>A</sub>T<sub>B</sub>。'
                 '正值表示独立相乘低估整段透射率。探针使用正侧起点，在三线性插值场上检查三次曲线的极值，'
                 '不包含 GPU 遍历裁剪。它独立于相机首碰实验。D 的量纲为概率差，表中按百分点报告。'
                 '共用格距与单核使用已有的离线结果，其他组按对应格距和缓存方式另行计算。</p>',
                 table(probe_rows,[("块与轴组合","pairs",",.0f"),("采样数","draws",",.0f"),
                    ("参考 D","D_ref_pp","+.3f"),("预测 D","D_pp","+.3f"),
                    ("D RMSE","D_rmse_pp",".3f"),("D RMSE 变化","D_rmse_change_pp","+.3f")])]
    lit = [r for r in rows if r["light_batches"]]
    if lit:
        html += ['<h2>完整光照</h2><p>只比较各 GPIS 方案。亮度 Y 由线性 RGB 计算，图像使用相同色调映射。'
                 '百分比变化以共用格距的云区平均亮度为基准。区间由配对的 8 spp 批次估计。</p>',
                 table(lit,[("光照 spp","lit_spp","d"),("平均 Y","mean_Y",".6f"),
                            ("亮度变化 %","Y_vs_shared_pct","+.3f"),("95% 半宽 %","Y_vs_shared_ci95_half_pct",".3f")]),
                 figures(images,"rgb")]
    html += ['<h2>逐像素透射率差</h2><p>下图为相对共用格距的 T 差值。红色更透，蓝色更不透。显示原始采样差值，含噪声。</p>'
             '<div class="scale">≤ −5 <i class="signed"></i> ≥ +5 个百分点</div>',
             figures({k:v for k,v in images.items() if k!="shared"},"relative_T"),
             '<h3>相对 PT 的逐像素 CDF 误差</h3><p>显示 81 个等距点上的原始 RMSE。灰色为统计范围外。</p>'
             '<div class="scale">0 <i class="hot"></i> ≥ 15 个百分点</div>',figures(images,"cdf"),
             f'''<h2>统计方法</h2>
<p>独立 PT 先导样本 {meta["pilot_spp"]} spp 中至少命中过一次的 {meta["roi"]:,} 个像素构成云区。
命中率介于 5% 与 95% 的 {meta["partial"]:,} 个像素为半透明区。CDF 按所有相机射线统计，未命中视为无限远。
对 [{grid[0]:g}, {grid[-1]:g}] 内经验 CDF 的平方差按世界距离精确积分，除以区间长度后在云区平均并开方。图中曲线先平均像素，正负差可能互相抵消。</p>
<p>相对 PT 的误差使用独立样本扣除采样方差。与共用格距直接对比时，同序号帧共享随机种子，
按帧配对并去除平方差展开中的同帧项。有效配对数取两组较小值。另用逐帧云区 T 差估计平均偏差的 95% 置信区间。
“未分辨”表示扣除采样方差后平方误差估计为负，横线表示未测量。</p></body></html>''']
    return "\n".join(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=ROOT)
    parser.add_argument("--source",type=Path,default=SOURCE,help="Previous PT and offline probe folder.")
    args = parser.parse_args()
    results, pictures = analyze(args.folder,args.source)
    columns = list(dict.fromkeys(k for row in results["rows"] for k in row))
    with (args.folder/"metrics.csv").open("w",encoding="utf8",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=columns)
        writer.writeheader()
        writer.writerows(results["rows"])
    (args.folder/"metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
    (args.folder/"report.html").write_text(report(results,pictures),encoding="utf8")
    print(args.folder/"report.html")
