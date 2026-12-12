"""Compare the paired Dragon GPIS denoising captures, without loading Falcor.

Run from the Falcor root with python -B Scene/TungstenGPIS/AnalyzeStatisticalDenoise.py.
The capture directory holds low.json, reference.json, reference.npz and one
<spp>.npz with linear RGB arrays A through F for each required sample count.
"""
import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np

from DenoiseReport import display, measure, png, read_rgb


DEFAULT = Path(__file__).resolve().parents[2] / "build/TungstenGPIS/statistical-denoise/DragonGPIS"
LEVELS = (1, 4, 16)
METHODS = dict(A="未滤波", B="颜色与方差", C="随机首碰", D="首碰深度分布",
               E="D + 法线统计", F="E + 近似高光响应")


def masks(target):
    """Define all regions from the independent reference, before comparing methods."""
    y = target @ np.array([.2126, .7152, .0722])
    # Attenuate isolated bright samples for mask selection only.
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (2, 2)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, pad, mode="edge"), 5, axis=axis)
        y = windows @ (np.array([1., 4., 6., 4., 1.]) / 16.)
    grad = np.hypot(*np.gradient(y))
    return {"highlight": y >= np.quantile(y, .98), "edge": grad >= np.quantile(grad, .95)}


def timings(low):
    gpu = {k: float(low["gpu_ms"][k]) for k in METHODS}
    build = low["guide_ms"]
    if not isinstance(build, dict):
        build = {k: build for k in "DEF"}
    guide = {k: float(build[k]) if k in "DEF" else 0. for k in METHODS}
    if not all(math.isfinite(x) and x > 0 for x in gpu.values()):
        raise ValueError("Expected positive per-method gpu_ms")
    if not all(math.isfinite(x) and x >= 0 for x in guide.values()):
        raise ValueError("Expected non-negative guide_ms")
    budgets = {n: max(gpu.values()) * n for n in LEVELS}
    # Select whole rendered samples, never interpolate quality between checkpoints.
    counts = {n: {k: math.floor(ms / t + 1.e-9) for k, t in gpu.items()} for n, ms in budgets.items()}
    return gpu, guide, budgets, counts


def collect(folder):
    low, ref = (json.loads((folder / (key + ".json")).read_text(encoding="utf-8")) for key in ("low", "reference"))
    if low["scene"] != "DragonGPIS" or any(low[k] != ref[k] for k in ("scene", "width", "height", "settings")):
        raise ValueError("Expected matching DragonGPIS camera dimensions and render settings")
    gpu, guide, budgets, counts = timings(low)
    needed = set(LEVELS).union(*(case.values() for case in counts.values()))
    if not needed.issubset(low["samples"]):
        raise ValueError(f"Missing sample counts in low.json: {sorted(needed.difference(low['samples']))}")
    if ref["samples"] <= max(needed) or max(low["seed"], ref["seed"]) < min(
            low["seed"] + max(low["samples"]), ref["seed"] + ref["samples"]):
        raise ValueError("The high-spp reference must use an independent sample stream")

    shape = (ref["height"], ref["width"], 3)
    with np.load(folder / "reference.npz") as arrays:
        hdr = read_rgb(arrays, "reference", shape)
    target = display(hdr)
    regions = masks(target)
    overlay = target * .36
    overlay[regions["edge"]] = [.22, .84, .92]
    overlay[regions["highlight"]] = [1., .69, .2]
    images = {"ref": png(target, folder / "reference.png"), "mask": png(overlay, folder / "regions.png")}
    for key in ("coverage", "normal", "key", "observed"):
        images[key] = base64.b64encode((folder / (key + ".png")).read_bytes()).decode("ascii")
    rows, frames = {}, {}
    for spp in sorted(needed):
        with np.load(folder / f"{spp}.npz") as arrays:
            for k in METHODS:
                if spp not in LEVELS and not any(case[k] == spp for case in counts.values()):
                    continue
                rgb = read_rgb(arrays, k, shape)
                mapped = display(rgb)
                delta = mapped - target
                name = f"{spp}-{k}"
                frames[name] = mapped
                row = rows[name] = dict(method=k, spp=spp, steady_ms=spp*gpu[k],
                                        cold_ms=spp*gpu[k]+guide[k], **measure(rgb-hdr, np.abs(delta)))
                for tag, mask in regions.items():
                    mse = float(np.mean(delta[mask] ** 2))
                    row[tag + "_psnr_db"] = -10 * math.log10(mse) if mse else "inf"
                    row[tag + "_mae"] = float(np.mean(np.abs(delta[mask])))
                    row[tag + "_mean_delta"] = float(np.mean(delta[mask]))
                images[name] = png(mapped, folder / f"{name}.png")
                images[name + "-error"] = png(np.abs(delta) * 4)
    # In budget mode the matched C image can have a different sample count.
    # Compute differences in floating point, before the PNG preview is quantized.
    changes = {}
    for n in LEVELS:
        for group in (dict.fromkeys(METHODS, n), counts[n]):
            baseline = f"{group['C']}-C"
            for k, spp in group.items():
                name = f"{spp}-{k}"
                pair = name + "-vs-" + baseline
                if k == "C" or pair in changes:
                    continue
                diff = np.abs(frames[name] - frames[baseline])
                changes[pair] = dict(mae=float(diff.mean()), below_one_level=float((diff.max(axis=2) < 1/255).mean()))
                images[pair] = png(diff * 8)
    # Average squared errors before decomposing. A mean of PSNRs cannot
    # be converted directly to a pooled MSE.
    for trial in low["trials"].values():
        psnr = np.asarray(trial["per_seed"])[:, 0]
        trial["mse"] = float(np.mean(10.**(-psnr/10.)))
        trial["bias_squared_estimate"] = trial["mse"] - trial["variance"]
    stats = dict(low=low, reference=ref, methods=METHODS, levels=LEVELS, gpu_ms=gpu, guide_ms=guide,
                 budget_ms=budgets, budget_spp=counts, rows=rows, changes=changes,
                 mask_pixels={k: int(mask.sum()) for k, mask in regions.items()})
    return stats, images


def report(folder):
    stats, images = collect(folder)
    (folder / "metrics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    data = json.dumps(dict(stats=stats, images=images), ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).replace("<", "\\u003c")
    (folder / "report.html").write_text(PAGE.replace("/*DATA*/", data), encoding="utf-8")
    for n in LEVELS:
        print(f"{n:2d} spp display PSNR (dB)", {k: stats["rows"][f"{n}-{k}"]["tm_psnr_db"] for k in METHODS})
    print(folder / "report.html")


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dragon · GPIS 统计引导降噪</title>
<style>
:root{color-scheme:dark;--fg:#ecf2f2;--dim:#a9bdc4;--accent:#8ce4cb;--panel:#172530;--line:#334552}
*{box-sizing:border-box}body{margin:0 auto;max-width:1640px;padding:20px;background:#0c141c;color:var(--fg);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,nav,nav div,figcaption{display:flex;align-items:center;flex-wrap:wrap;gap:6px}header,figcaption{justify-content:space-between}
h1,h2{margin:0;font-size:22px;font-weight:600}h2{font-size:17px;margin:20px 0 8px}p,small,#summary{color:var(--dim)}p{margin:7px 0}
nav{gap:9px 22px;margin-top:14px}button{font:inherit;color:inherit;padding:5px 12px;border-radius:5px;cursor:pointer;background:var(--panel);border:1px solid var(--line)}
button:hover{border-color:var(--accent)}button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#13221f}
#grid,#guides{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:10px}
figure{margin:0;background:var(--panel);border-radius:6px;overflow:hidden}figcaption{padding:6px 9px;font-size:13px}
.port{position:relative;aspect-ratio:2;overflow:hidden;background:black}img{position:absolute;display:block}
.scroll{overflow:auto}table{border-collapse:collapse;text-align:right;width:100%;white-space:nowrap}th,td{border-bottom:1px solid var(--line);padding:5px 9px}
th{font-weight:500;color:var(--dim);background:var(--panel)}th:first-child,td:first-child{text-align:left}tr:hover{background:#1a3038}
.best,strong{color:var(--accent)}.warm{color:#ffb033}.cool{color:#38d6ea}
@media(max-width:1080px){#grid,#guides{grid-template-columns:repeat(2,minmax(0,1fr))}body{padding:12px}}
@media(max-width:540px){#grid{gap:6px}figcaption{padding:4px 6px}button{padding:4px 8px}}
</style>
<header><h1>Dragon　<strong>GPIS 统计引导降噪</strong></h1><span id="summary"></span></header>
<nav><div id="spp"></div><div id="mode"></div><div id="view"></div><div id="crop"></div></nav>
<p id="budget"></p>
<section id="grid"></section>
<h2>误差与耗时</h2>
<div class="scroll"><table>
<thead><tr><th>方法</th><th>SPP</th><th>PSNR ↑</th><th>相比 C</th><th>亮区 PSNR ↑</th><th>强边缘 PSNR ↑</th><th>MAE ↓</th><th>HDR RMSE ↓</th><th>与 C 差 &lt; 1 级</th><th>单帧 ms</th><th>构建 ms</th><th>累计 ms</th><th>含构建 ms</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p id="timing"></p>
<p>每帧每像素一条路径。累计时间按稳定帧 GPU 时间乘以 SPP 估算，含构建时间再计入一次静态统计引导的生成开销。选 1 SPP 可对比首帧。相机或场景改变后应重新计算引导。</p>
<h2>多组随机种子复核</h2>
<p id="repeatInfo"></p>
<div class="scroll"><table>
<thead><tr><th>方法</th><th>平均 PSNR ± 标准差</th><th>相比 C</th><th>优于 C 的组数</th><th>亮区 PSNR</th><th>强边缘 PSNR</th><th>平均 MSE</th><th>像素方差</th><th>偏差平方估计</th><th>较 C 方差降低</th></tr></thead>
<tbody id="trials"></tbody></table></div>
<p>统计量在显示域计算。每个像素和通道先按种子计算样本方差，再取全图平均。以各组平均 MSE 减去该方差来估计相对固定参考图的偏差平方。这个估计仍包含参考图噪声和非线性色调映射的影响。</p>
<h2>引导信号</h2>
<section id="guides"></section>
<p id="guideInfo"></p>
<p>统计引导在像素中心做一次确定性积分。近似消光使用局部梯度分布，忽略相关长度的导数和沿程长距离相关性。可见法线矩使用均方根长度近似归一化。主光响应只作为方向特征，忽略阴影与菲涅耳项。所有颜色仍来自原始 Lattice 求交与路径追踪。</p>
<h2>如何读图</h2>
<p id="conditions"></p>
<p>PSNR（dB）与 MAE 使用 Reinhard 映射和 1/2.2 次幂后的 RGB。误差图显示与参考的逐通道绝对差放大 4 倍。HDR RMSE 使用原始线性 RGB。绿色标记当前组的最佳值。</p>
<p>差异图保留 C 原图，其余方法显示与 C 的绝对差放大 8 倍。表中统计显示域三个通道变化均小于 1/255 的像素占比。计算使用量化前数值，同时间预算下还可能包含采样数变化的影响。</p>
<p>用 5 × 5 二项式核平滑参考图的显示亮度后，取最亮的 2% 和梯度最大的 5% 像素作为固定评价区域。两区可能重叠，涵盖背景边界，不能精确分离镜面反射和物体轮廓。误差对未经平滑的参考图计算。局部裁剪仅用于看图，表格始终以全图及固定掩膜为准。</p>
<script>
const {stats:s,images}=/*DATA*/;
const $=id=>document.getElementById(id), keys=Object.keys(s.methods);
const f=(x,n=2)=>Number.isFinite(+x)?Number(x).toFixed(n):'∞';
const state={spp:4,mode:0,view:0,crop:0};
const controls={spp:s.levels.map(n=>n+' spp'),mode:['同 SPP','同时间预算'],view:['渲染图','绝对误差 ×4','与 C 差异 ×8'],crop:['全图','躯干亮区','龙角轮廓']};
for(const [id,labels] of Object.entries(controls)){
  labels.forEach((label,i)=>{
    const button=document.createElement('button');
    button.textContent=label;
    button.onclick=()=>{state[id]=(id==='spp'?s.levels[i]:i);render()};
    $(id).append(button);
  });
}
function panel(label,info,key,container='grid'){
  const card=document.createElement('figure');
  card.innerHTML='<figcaption><span>'+label+'</span><small>'+info+'</small></figcaption><div class="port"><img></div>';
  const img=card.querySelector('img');
  img.src='data:image/png;base64,'+images[key];
  img.alt=label;
  const [x,y,w]=[[0,0,512],[160,112,96],[98,25,96]][state.crop];
  Object.assign(img.style,{width:51200/w+'%',left:-100*x/w+'%',top:-200*y/w+'%',imageRendering:state.crop?'pixelated':'auto'});
  $(container).append(card);
}
function render(){
  for(const id of Object.keys(controls)){
    [...$(id).children].forEach((button,i)=>button.setAttribute('aria-pressed',state[id]===(id==='spp'?s.levels[i]:i)));
  }
  const n=state.spp, names=keys.map(k=>(state.mode?s.budget_spp[n][k]:n)+'-'+k);
  const rows=names.map(name=>s.rows[name]);
  const pair=name=>name+'-vs-'+names[2];
  $('budget').textContent=state.mode?'稳定帧预算 '+f(s.budget_ms[n])+' ms。按最慢方法的 '+n+' 帧设定上限，取各方法能完成的最大整数 SPP。'+
    (rows.every(r=>r.spp===n)?'各方法在此预算下的 SPP 相同。':''):'所有方法共用前 '+n+' 条路径。';
  $('grid').replaceChildren();
  for(let i=0;i<keys.length;i++){
    const k=keys[i], r=rows[i];
    const image=state.view===1?names[i]+'-error':state.view===2&&k!=='C'?pair(names[i]):names[i];
    panel(k+'　'+s.methods[k],r.spp+' spp · '+f(r.tm_psnr_db)+' dB',image);
    if(k==='C')panel('Lattice 参考',s.reference.samples+' spp','ref');
  }
  panel('评价区域','<span class="warm">亮区</span> · <span class="cool">强边缘</span>','mask');
  $('rows').replaceChildren();
  for(const r of rows){
    const tr=$('rows').insertRow(), k=r.method, gain=r.tm_psnr_db-rows[2].tm_psnr_db;
    const write=(text,best=false)=>{const td=tr.insertCell();td.textContent=text;if(best)td.className='best'};
    const metric=(field,digits=2,lower=false)=>write(f(r[field],digits), +r[field]===(lower?Math.min:Math.max)(...rows.map(o=>+o[field])));
    write(k+'　'+s.methods[k]);write(r.spp);metric('tm_psnr_db');
    write(k==='C'?'—':(gain>=0?'+':'')+f(gain,3));
    metric('highlight_psnr_db');metric('edge_psnr_db');metric('tm_mae',5,true);metric('hdr_rmse',4,true);
    write(k==='C'?'—':f(100*s.changes[pair(r.spp+'-'+k)].below_one_level,1)+'%');
    write(f(s.gpu_ms[k],3));write(f(s.guide_ms[k],3));write(f(r.steady_ms));write(f(r.cold_ms));
  }
  $('trials').replaceChildren();
  const reps=s.low.seeds.length, base=s.low.trials[names[2]];
  $('repeatInfo').textContent=reps+' 组互不重叠的样本序列。每组 A–F 共用相同路径。上方图像和单次误差来自第一组。';
  for (const name of names){
    const r=s.low.trials[name], k=s.rows[name].method, tr=$('trials').insertRow();
    const gain=r.psnr[0]-base.psnr[0];
    const wins=r.per_seed.filter((v,i)=>v[0]>base.per_seed[i][0]).length;
    for(const value of [k+'　'+s.methods[k],f(r.psnr[0],3)+' ± '+f(r.std[0],3),
       k==='C'?'—':(gain>=0?'+':'')+f(gain,3),k==='C'?'—':wins+' / '+reps,
       f(r.psnr[1]),f(r.psnr[2]),r.mse.toExponential(3),r.variance.toExponential(3),
       r.bias_squared_estimate.toExponential(3),k==='C'?'—':f(100*(1-r.variance/base.variance),1)+'%'])
      tr.insertCell().textContent=value;
  }
  $('guides').replaceChildren();
  panel('预测覆盖率','确定性积分','coverage','guides');
  panel('实测覆盖率',reps*Math.max(...s.low.samples)+' spp','observed','guides');
  panel('可见法线均值','乘以覆盖率','normal','guides');
  panel('主光响应','对数压缩','key','guides');
  const checks=s.low.guide_checks;
  $('guideInfo').textContent='预测平均覆盖率 '+f(100*checks.mean_coverage)+'%，实测 '+f(100*checks.sample_coverage)+'%，逐像素平均绝对差 '+f(checks.coverage_mae,4)+'。实测覆盖率包括相机抖动与有限采样误差。';
}
$('summary').textContent=s.low.width+' × '+s.low.height+'　·　独立参考 '+s.reference.samples+' spp';
$('timing').textContent='稳定帧耗时包含追踪、累积与相应滤波。'+(s.low.timing_frames?'每项计时 '+s.low.timing_frames+' 帧。':'');
$('conditions').textContent='低采样种子 '+s.low.seed+'，参考种子 '+s.reference.seed+'。原始 Lattice GPIS 参考仍有采样噪声，结果反映这个视角与样本序列下的重建误差。';
render();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT, help="Directory containing low.json and reference.json.")
    report(parser.parse_args().root)
