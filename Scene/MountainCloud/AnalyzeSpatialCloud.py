"""Compare GPU first flights through a spatial GPIS grid to the native Sunrise VDB.

Use independent PT pilot and reference sequences. GPIS captures are subfolders
of --folder with depth.npy, and optionally rgb.npy and timings.json. Only the
GPIS captures are compared for illumination. Run with regular Python + NumPy/SciPy.
"""
import argparse
import csv
from html import escape
import json
from pathlib import Path

import numpy as np

import AnalyzeStationaryCloud as stats

ROOT = Path(__file__).resolve().parents[2] / "build/sunrise/spatial-pair"
LABELS = {"pt": "原始 VDB · PT"}
for suffix, fit in [("", "块内"), ("_fit", "跨格"), ("_joint", "跨格 + D")]:
    for name, model in [("single", "单核"), ("constant", "固定占比双核"), ("pair", "空间变占比双核")]:
        LABELS[name+suffix] = f"{model} · {fit}"
COLORS = ("#bc561d", "#00776a", "#7650ae", "#cb396c", "#347da8", "#716d39", "#ab2828", "#1d65bb", "#009a47")


def timing(folder):
    path = folder / "timings.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf8"))
    ms = {k: float(data[k]) for k in ("primary_ms", "lit_ms") if data.get(k) is not None}
    if any(not np.isfinite(t) or t < 0 for t in ms.values()):
        raise ValueError(f"Invalid timing in {path}")
    return ms


def read_depth(path, shape=None):
    samples = stats.depth(path, shape)
    if samples.dtype.kind != "f" or np.any((samples < 0) & (samples != -1)):
        raise ValueError(f"{path} must hold floating point distances and -1 for misses.")
    return samples


def probabilities(d, split):
    # Count late first hits on the original rays, including misses in the denominator.
    # Summing late-hit and miss probabilities gives the survival up to the split.
    t = np.mean(d < 0, axis=0)
    late = np.mean(d > split, axis=0)
    return {"T": t, "early": 1.-t-late, "late": late}


def region_details(curves, partial):
    # Reuse the exact empirical CDF integration with the reduced set of pixels.
    result = {key: curves[key][partial] for key in ("x", "cdf", "T")}
    result["partialT"], result["depth"] = curves["partialT"], curves["depth"]
    if "pair_sum" in curves:
        result["pair_sum"] = curves["pair_sum"][partial]
    return result


def bernoulli_rmse(p, q, n, m):
    corrected = ((p-q)**2 - p*(1.-p)/(n-1) - q*(1.-q)/(m-1)).mean()
    return 100.*float(np.sqrt(corrected)) if corrected >= 0 else None


def signed_map(delta):
    # Saturate at +/- 25 percentage points. Bright red means positive.
    v = np.clip(delta[..., None]/.25, -1., 1.)
    zero = np.array([.95, .955, .93])
    color = np.where(v > 0, [.78, .19, .08], [.06, .32, .60])
    return stats.png(zero + np.abs(v)*(color-zero))


def candidate_images(prob, truth, curves, ref, roi):
    result = {key: signed_map(value-truth[key]) for key, value in prob.items()}
    result["opacity"] = stats.png(np.repeat((1.-prob["T"])[..., None], 3, axis=-1))
    diff = np.sqrt(np.mean((curves["cdf"]-ref["cdf"])**2, axis=1))
    x = np.clip(diff/.15, 0., 1.)
    rgb = np.full((*roi.shape, 3), .87)
    rgb[roi] = np.array([.07, .16, .23])+x[:, None]*[.93, .62, .03]
    result["cdf"] = stats.png(rgb)
    return result


def lighting(path, roi):
    rgb = np.load(path, mmap_mode="r")
    if rgb.shape != (1, *roi.shape, 3):
        return stats.lighting(path, roi)
    # A single batch supports a point estimate but no paired uncertainty.
    if not np.isfinite(rgb).all():
        raise ValueError(f"Non-finite radiance in {path}")
    y = rgb[:, roi].mean(1, dtype=np.float64) @ [.2126, .7152, .0722]
    x = np.maximum(rgb[0].astype(float)-.004, 0.)
    color = ((x*(6.2*x+.5))/(x*(6.2*x+1.7)+.06))**2.2
    return y, stats.png(np.where(color<.0031308,12.92*color,1.055*color**(1/2.4)-.055))


def parameter_maps(folder):
    # Ignore the vacuum padding and nodes where the local fit saw no density.
    if not (folder/"single.npz").is_file():
        return {}
    with np.load(folder/"single.npz") as inputs:
        mask = inputs["u"] < 4.
    if not mask.any():
        return {}
    out = dict(y=int(mask.sum(axis=(0,2)).argmax()), nodes=int(mask.sum()), planes={})
    for name in ("pair", "pair_fit", "pair_joint"):
        if not (folder/(name+".npz")).is_file():
            continue
        with np.load(folder/(name+".npz")) as data:
            mean, w = data["u"], np.sin(data["theta"])**2
        if mean.shape!=mask.shape or w.shape!=mask.shape:
            raise ValueError("Inconsistent parameter grid sizes")
        pct = np.quantile(w[mask],[.1,.5,.9])
        out["planes"][name] = dict(q10=pct[0], median=pct[1], q90=pct[2], mean=float(w[mask].mean()), images=[])
        for y in range(1, mask.shape[1]-1):
            layer = []
            for values in ((mean+1.5)/5.5, w/.9):
                t = np.clip(values[:,y,:,None],0.,1.)
                lo, mid, hi = np.array([[19,46,81],[39,159,148],[250,207,93]])/255.
                rgb = mid+np.maximum(1-2*t,0)*(lo-mid)+np.maximum(2*t-1,0)*(hi-mid)
                layer.append(stats.png(np.where(mask[:,y,:,None],rgb,.93)))
            out["planes"][name]["images"].append(layer)
    return out if out["planes"] else {}


def analyze(folder):
    pt = folder / "pt"
    pilot = read_depth(pt / "pilot.npy")
    pilot_spp = len(pilot)
    hits = pilot[pilot >= 0]
    if hits.size == 0:
        raise ValueError("No first hits in the independent PT pilot")
    lo = float(np.floor(hits.min()))
    hi = max(lo+1., float(np.ceil(hits.max())))
    split = float(np.median(hits))
    grid = np.linspace(lo, hi, 81)
    p = np.mean(pilot >= 0, axis=0)
    roi = p > 0
    partial = (p[roi] > .05) & (p[roi] < .95)
    del pilot, hits
    # stats.describe expects a nonempty mask. Suppress all partial metrics below
    # if there are no partial pixels instead of exporting a misleading average.
    part = partial if partial.any() else np.ones_like(partial)
    d = read_depth(pt / "depth.npy", roi.shape)
    m = len(d)
    truth = probabilities(d, split)
    ref = stats.describe(d, roi, part, grid)
    ref["pair_sum"] = stats.pair_sum(ref["x"])
    part_ref = region_details(ref, part)
    pt_stats = dict(spp=m, hit_depth=ref["depth"], partial_T=float(ref["T"][part].mean()) if partial.any() else None,
                    **{k: float(v[roi].mean()) for k,v in truth.items()}, **timing(pt))
    meta = dict(width=roi.shape[1], height=roi.shape[0], pilot_spp=pilot_spp,
                roi=int(roi.sum()), partial=int(partial.sum()), interval=[lo, hi], split=split,
                grid=grid.tolist(), ref=pt_stats, rows=[], curves={"pt": ref["cdf"].mean(0).tolist()})
    images = {"pt": {"opacity": stats.png(np.repeat((1.-truth["T"])[...,None], 3, axis=-1))}}
    folders = [p for p in folder.iterdir() if p.is_dir() and p != pt and (p/"depth.npy").is_file()]
    order = {name: i for i,name in enumerate(LABELS)}
    folders.sort(key=lambda p: (order.get(p.name, len(order)), p.name))
    if (folder/"probe.csv").is_file():
        with (folder/"probe.csv").open(encoding="utf8",newline="") as fp:
            meta["probe"] = {r["model"]: {k:float(v) for k,v in r.items() if k!="model"}
                             for r in csv.DictReader(fp)}
    if not folders:
        raise ValueError(f"No GPIS captures under {folder}")
    for directory in folders:
        tag = directory.name
        d = read_depth(directory / "depth.npy", roi.shape)
        n = len(d)
        prob = probabilities(d, split)
        curves = stats.describe(d, roi, part, grid)
        row = stats.compare(tag, curves, ref)
        row.update(timing(directory))
        row["T_raw_rmse_pp"] = 100.*float(np.sqrt(np.mean((curves["T"]-ref["T"])**2)))
        if partial.any():
            metrics = stats.compare(tag, region_details(curves, part), part_ref)
            row.update(partial_T_rmse_pp=metrics["T_rmse_pp"], partial_cdf_rmse_pp=metrics["cdf_rmse_pp"])
        else:
            row.update(partial_T=None, partial_bias_pp=None, partial_T_rmse_pp=None, partial_cdf_rmse_pp=None)
        for phase in ("early", "late"):
            x, y = prob[phase][roi], truth[phase][roi]
            row[phase] = float(x.mean())
            row[phase+"_bias_pp"] = 100.*float((x-y).mean())
            row[phase+"_rmse_pp"] = bernoulli_rmse(x,y,n,m)
        # A reference-only mask can hide clouds extending beyond its edge.
        row["outside_hit_bias_pp"] = (100.*float((truth["T"]-prob["T"])[~roi].mean())
                                       if (~roi).any() else None)
        images[tag] = candidate_images(prob, truth, curves, ref, roi)
        if (directory/"rgb.npy").exists() and ("lit_ms" in row or not (directory/"timings.json").exists()):
            y, images[tag]["rgb"] = lighting(directory/"rgb.npy", roi)
            row.update(light_batches=len(y), mean_Y=float(y.mean()))
            if row["mean_Y"] < 0:
                raise ValueError(f"Negative mean radiance in {directory}")
        # No per-batch pairing assumption for optional captures with other seeds.
        row.pop("Y_ci95_half_pct", None)
        if tag != "single" and meta["rows"] and meta["rows"][0]["case"] == "single":
            base = meta["rows"][0]["mean_Y"]
            if row["mean_Y"] is not None and base:
                row["Y_change_pct"] = 100.*(row["mean_Y"]/base-1.)
        meta["rows"].append(row)
        meta["curves"][tag] = curves["cdf"].mean(0).tolist()
        print(tag, "CDF RMSE",row["cdf_rmse_pp"], "T RMSE",row["T_rmse_pp"],
              "partial T bias",row["partial_bias_pp"], "early",row["early_bias_pp"], "late",row["late_bias_pp"])
        del curves
    images["parameters"] = parameter_maps(folder)
    return meta, images


def label(tag):
    return escape(LABELS.get(tag,tag))


def table(rows, columns):
    html = ['<div class="scroll"><table><thead><tr><th>捕获</th>']
    html.extend(f"<th>{col}</th>" for col, _, _ in columns)
    html.append('</tr></thead><tbody>')
    for r in rows:
        html.append(f'<tr><td>{label(r["case"])}</td>')
        for _, key, fmt in columns:
            value = r.get(key)
            if value is None:
                text = "未分辨" if key.endswith("rmse_pp") and key in r else "—"
            else:
                text = format(value, fmt)
            html.append(f"<td>{text}</td>")
        html.append('</tr>')
    html.append('</tbody></table></div>')
    return ''.join(html)


def figures(images, key):
    html = ['<div class="grid photos">']
    for tag, pics in images.items():
        if key not in pics:
            continue
        html.append(f'<figure><figcaption>{label(tag)}</figcaption>'
                    f'<img alt="{label(tag)} {key}" src="data:image/png;base64,{pics[key]}"></figure>')
    return ''.join(html)+'</div>'


def field_view(maps):
    planes = maps["planes"]
    rows = [dict(case=k,**v) for k,v in planes.items()]
    count = len(rows[0]["images"])
    options = "".join(f'<option value="{k}">{label(k)}</option>' for k in reversed(planes))
    return f"""<h2>长核占比在云中如何变化</h2>
<p>取初始单核归一化均值小于 4 的 {maps["nodes"]:,} 个节点。每个节点的长核方差占比为 w = sin²θ。
表中统计全部所选节点，切片只显示指定高度。浅灰表示掩码以外的节点。</p>
{table(rows,[("第 10 百分位","q10",".1%"),("中位数","median",".1%"),("第 90 百分位","q90",".1%"),("平均占比","mean",".1%")])}
<label>拟合方式 <select id="fit">{options}</select></label>　
<label>高度层 <input type="range" id="height" min="1" max="{count}" value="{maps["y"]}"> <output id="level"></output> / {count}</label>
<div class="grid"><figure>归一化均值 u　−1.5 <i class="ramp"></i> 4<img id="u" alt="均值场 XZ 切片"></figure>
<figure>长核方差占比 w　0 <i class="ramp"></i> 90%<img id="w" alt="占比场 XZ 切片"></figure></div>
<script>
const slices={json.dumps({k:v['images'] for k,v in planes.items()})};
const fit=document.querySelector('#fit'), y=document.querySelector('#height');
function showSlice(){{
  document.querySelector('#level').textContent=y.value;
  const layer=slices[fit.value][y.value-1];
  for(const [i,id] of ['u','w'].entries())document.getElementById(id).src='data:image/png;base64,'+layer[i];
}}
fit.onchange=y.oninput=showSlice;
showSlice();
</script>"""


def report(meta, images):
    maps = images.pop("parameters",{})
    ref, rows = meta["ref"], meta["rows"]
    pt = dict(case="pt", **ref)
    grid = np.asarray(meta["grid"])
    curves = {tag: np.array(q) for tag,q in meta["curves"].items()}
    colors = {tag:COLORS[i%len(COLORS)] for i,tag in enumerate(list(curves)[1:])}
    stats.COLORS.update(colors)
    html = [STYLE, '<small>SUNRISE　/　GPU 首碰统计</small><h1>跨体素云场中的单核与双核 GPIS</h1>',
            f'<p>同一机位，{meta["width"]} × {meta["height"]}。纯云参考用路径追踪（PT）对 SunriseClouds.vdb 的原始网格采样。'
            '单核与双核都从粗体素中心的局部拟合结果生成空间场，再沿相机射线跨格求交。</p>',
            '<p>三个模型共用 37 × 8 × 34 个节点和短相关长度 0.021。双核的长相关长度固定为 0.336，长核方差占比取全局常数 12.5% 或随空间变化。'
            '三线性插值均值和混合角，格距为 0.0105。同一条射线跨体素复用两组独立的随机系数。</p>',
            '<p>“块内”用六个轴向的细密度透射率拟合每个粗块。“跨格”继续用随机方向穿云射线校准插值场。“跨格 + D”同时约束局部两段透射率的相关性。'
            '所有模型都可调整均值，只有空间变占比模型可调整每个节点的混合角。校准未使用相机参考图。</p>',
            '<h2>首碰与透射率</h2><p>透射率 T 为整条射线的逃逸概率。CDF 为到指定距离时已经首碰的概率，未命中始终计入分母。'
            '所有 RMSE 和偏差均为百分点，除标注原始值的列之外，RMSE 已扣除蒙特卡洛采样方差。正偏差代表候选值高于 PT。</p>',
            table([pt,*rows], [("spp","spp","d"),("T","T",".3%"),("T 偏差","T_bias_pp","+.3f"),
                              ("T RMSE","T_rmse_pp",".3f"),("CDF RMSE<br>原始","cdf_raw_rmse_pp",".3f"),
                              ("CDF RMSE<br>扣噪后","cdf_rmse_pp",".3f"),("命中均距","hit_depth",".4f"),
                              ("云区外命中<br>偏差","outside_hit_bias_pp","+.3f")])]
    probe = [dict(case=r["case"], **meta["probe"][r["case"]]) for r in rows if r["case"] in meta.get("probe",{})]
    if probe:
        html.extend(['<h2>局部两段透射率</h2>',
                     '<p>将粗块沿各轴切成两半。D = T(整段) − T(前半) T(后半)。各项先在横截面平均，后半段单测时从中点重新出发。'
                     '正值说明独立相乘低估整段透射率。细密度参考的 D 来自同一组横向位置上的透射率变化。</p>',
                     f'<p>参考平均 D 为 <b>{probe[0]["D_ref_pp"]:+.3f}</b> 个百分点。共 {int(probe[0]["pairs"]):,} 组半透明粗块与轴向组合，'
                     f'每组 {int(probe[0]["draws"]):,} 次采样。离线探针在插值场上检验三次曲线极小值，按起点为正做条件化，关闭逐格裁剪。'
                     '按块和方向统计 RMSE，使用独立组估计消除乘积和平方项的抽样偏差。D 衡量局部效应，不能直接推断整幅图的精度。</p>',
                     table(probe, [("平均 D","D_pp","+.3f"),("正向 D","D_forward_pp","+.3f"),
                                   ("反向 D","D_reverse_pp","+.3f"),("D RMSE","D_rmse_pp",".3f")])])
    if maps:
        html.append(field_view(maps))
    if meta["partial"]:
        html.extend(['<h2>相机射线的半透明区</h2>',
                     table([pt,*rows], [("T","partial_T",".3%"),("T 偏差","partial_bias_pp","+.3f"),
                                      ("T RMSE","partial_T_rmse_pp",".3f"),("CDF RMSE","partial_cdf_rmse_pp",".3f")])])
    html.extend([f'<h3>首碰出现在前段还是后段</h3><p>用独立 PT 先导样本的命中距离中位数 {meta["split"]:.4f} 切分。'
                 '前段命中包括切分点，后段命中只含实际发生在更远处的首碰。两段命中率与 T 相加等于 100%。这里没有在切分点重启射线，也没有用两段首碰率估计透射率协方差。</p>',
                 table([pt,*rows],[("前段命中","early",".3%"),("偏差","early_bias_pp","+.3f"),("RMSE","early_rmse_pp",".3f"),
                                  ("后段命中","late",".3%"),("偏差","late_bias_pp","+.3f"),("RMSE","late_rmse_pp",".3f"),
                                  ("逃逸","T",".3%")]),
                 '<p class="legend"><b>┄ PT</b> '+"　".join(f'<b style="color:{c}">━ {label(k)}</b>' for k,c in colors.items())+'</p>',
                 '<div class="grid">'+stats.plot(grid,curves)+stats.plot(grid,curves,True)+'</div>',
                 '<p class="note">图中曲线取云区平均，不同像素上的正负差可能抵消。表中先逐像素积分平方差。</p>'])
    timings = [("首碰 (ms)","primary_ms",".3f"),("光照 (ms)","lit_ms",".3f")]
    present = [col for col in timings if any(col[1] in row for row in [pt,*rows])]
    if present:
        html.extend(['<h2>渲染计时</h2><p>每帧 1 spp，记录墙钟时间的中位数，包含 GPU 同步和结果读回。长核支撑区超出当前缓存容量，需要重算权重和系数。横线表示未测量。</p>',
                     table([pt,*rows],present)])
    lit = [row for row in rows if row["light_batches"] is not None]
    if lit:
        html.extend(['<h2>GPIS 纯云光照</h2><p>以相同色调映射显示完整光照。亮度 Y 采用云区线性 RGB 均值计算，'
                     '只评估 GPIS 之间的变化。PT 未提供可比的光照参考。</p>',figures(images,"rgb")])
        lit = [dict(row, lit_spp=8*row["light_batches"]) for row in lit]
        html.append(table(lit,[("光照 spp","lit_spp","d"),("平均 Y","mean_Y",".5f"),("相对单核变化 (%)","Y_change_pct","+.3f")]))
    html.extend(['<h2>逐像素对照</h2><p>不透明度 1 − T 越高越白。所有差值图显示未扣除噪声的样本均值。'
                 '前后段和透射率差值图保留整帧，CDF 误差图只显示云区。</p>',
                 '<h3>首碰概率 1 − T</h3>',figures(images,"opacity"),
                 '<h3>逐像素 CDF 均方根误差</h3><p>用 81 个等距点近似，仅供可视化。浅灰色为云区之外。</p>',
                 '<div class="scale">0 <i class="hot"></i> ≥ 15 个百分点</div>',figures(images,"cdf"),
                 '<h3>相对 PT 的透射率与命中概率差</h3>'
                 '<div class="scale">≤ −25 <i class="signed"></i> ≥ +25 个百分点</div>'
                 '<p class="note">蓝色表示偏低，红色表示偏高，浅色表示接近零。T 偏高表示更透，命中率偏高表示该段更容易首碰。</p>'])
    for key,title in (("T","透射率 T 偏差"),("early","前段命中率偏差"),("late","后段命中率偏差")):
        html.extend([f'<h3>{title}</h3>',figures(images,key)])
    html.append(f"""<h2>统计方法</h2>
<p>用独立 PT 先导样本 {meta["pilot_spp"]} spp 固定云区，在 {meta["roi"]:,} 个至少一次命中的像素中，
有 {meta["partial"]:,} 个像素的先导命中率处于 5% 至 95% 之间，以此定义半透明区。云区外命中偏差在其余像素上计算。
命中均距仅对命中的射线求平均，单位为世界距离。</p>
<p>用先导命中范围向外取整得到 [{grid[0]:g}, {grid[-1]:g}]。CDF 误差逐像素对区间内经验阶梯函数的平方差做精确积分，
再除以区间长度、在云区平均并开方。计算积分时把未命中放到上界，逃逸概率另算。使用独立参考路径和 GPIS 路径，
通过去掉组内自身配对扣除抽样方差。各概率的平方误差同样扣除二项采样方差。负的去噪平方误差表示此次采样量不足以区分，表中标为“未分辨”。</p>
</body></html>""")
    return "\n".join(html)


STYLE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Sunrise · 跨体素云场对照</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:2rem 3%;max-width:1200px;font:16px/1.67 system-ui,sans-serif;color:#173145;background:#f6f9fa;
font-variant-numeric:tabular-nums}
p,figure{margin:.4rem 0}small,.note,.scale{font-size:14px;color:#51677b}
h1{margin:.25em 0;font-size:clamp(24px,3.2vw,32px)}h2{margin:1.3em 0 .15em;font-size:22px}
h3{font-size:17px;margin:1em 0 .2em}.scroll{overflow:auto;margin:.8em 0}
table{width:100%;white-space:nowrap;border-collapse:collapse;background:white}
th,td{padding:8px 10px;border-bottom:1px solid #dbe5eb;text-align:right}
td:first-child,th:first-child{text-align:left}th{background:#e6eff2;font-size:14px;line-height:1.35}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:.45rem 0}
figure{background:white;border-radius:8px;padding:10px;min-width:0}
.photos{grid-template-columns:repeat(3,minmax(0,1fr))}.photos figure:first-child:nth-last-child(10){grid-column:2}
.photos figure:first-child:nth-last-child(10)+figure{grid-column:1}
figcaption{font-weight:600}img,svg{width:100%;display:block;margin-top:.3em}img{image-rendering:pixelated}
svg{font-size:14px;fill:#334f5c}.legend{margin-top:1em}.scale i{display:inline-block;width:160px;height:12px;
margin:0 8px;border-radius:2px}.hot{background:linear-gradient(90deg,#12293b,#ffc740)}
.signed{background:linear-gradient(90deg,#0f5299,#f2f4ed,#c73014)}
.ramp{display:inline-block;width:25%;height:12px;background:linear-gradient(90deg,#132e51,#279f94,#facf5d)}
select,input{vertical-align:middle;font:inherit;accent-color:#00776a}select{padding:5px 9px}
@media(max-width:730px){.grid{grid-template-columns:1fr}.photos figure{grid-column:1!important}body{padding:15px 10px}table{font-size:14px}}
</style></head><body>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    folder = parser.parse_args().folder
    results, pictures = analyze(folder)
    columns = dict.fromkeys(k for row in results["rows"] for k in row)
    with (folder / "metrics.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(results["rows"])
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    (folder / "report.html").write_text(report(results, pictures), encoding="utf8")
    print(folder / "report.html")
