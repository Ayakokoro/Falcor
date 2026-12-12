"""Compare the Dragon Macrofacet and Lattice captures offline, without running Falcor.

Run python -B Scene/TungstenGPIS/MacrofacetReport.py from the repository root.
The input folder contains meta.json, volume.npz (spp1, spp4, spp16, reference,
coverage), lattice.npz (reference and optional coverage), and 1/4/16.npz (A).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from DenoiseReport import display, measure, png, read_rgb


DEFAULT = Path(__file__).resolve().parents[2] / "build/TungstenGPIS/macrofacet/DragonGPIS"
LEVELS = (1, 4, 16)


def coverage(arrays, shape):
    p = arrays["coverage"].astype(np.float64)
    if p.shape != shape[:2] or not np.isfinite(p).all() or p.min() < -.001 or p.max() > 1.001:
        raise ValueError("Expected a finite H x W coverage map in [0,1]")
    return p.clip(0., 1.)


def collect(folder):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    shape = (meta["height"], meta["width"], 3)
    spp = {"volume": meta["samples"], "lattice": meta.get("lattice_samples", meta["samples"])}
    ms = {k: float(meta[k + "_ms"]) for k in spp}
    if min(spp.values()) <= max(LEVELS) or not all(math.isfinite(t) and t > 0 for t in ms.values()):
        raise ValueError("Expected high-spp references and positive GPU pass times")
    refs, maps, images = {}, {}, {}
    for k in spp:
        with np.load(folder / f"{k}.npz") as data:
            refs[k] = read_rgb(data, "reference", shape)
            if k == "volume" or "coverage" in data:
                maps[k] = coverage(data, shape)
    shown = {k: display(rgb) for k, rgb in refs.items()}
    for k, values in shown.items():
        images[k] = png(values, folder / f"{k}.png")
    png(np.concatenate((shown["lattice"], shown["volume"]), axis=1), folder / "comparison.png")
    cover = {}
    for k, p in maps.items():
        cover[k] = float(p.mean())
        images[k + "_coverage"] = png(np.repeat(p[..., None], 3, axis=2), folder / f"{k}-coverage.png")
    if "lattice" in maps:
        diff = np.abs(maps["volume"] - maps["lattice"])
        cover["mae"] = float(diff.mean())
        images["coverage_error"] = png(np.repeat(4. * diff[..., None], 3, axis=2))
    # This common screen-space mask only limits measurements. It never changes
    # the images or weights in the whole-frame metrics.
    mask = np.maximum.reduce(list(maps.values())) >= .5
    if not mask.any():
        raise ValueError("No pixels with at least 50% Dragon coverage")

    def compare(rgb, mapped, target, tag):
        error = np.abs(mapped - shown[target])
        images[tag] = png(4 * error, folder / f"{tag}.png" if tag == "reference_error" else None)
        linear = rgb - refs[target]
        row = measure(linear, error)
        row["object"] = measure(linear[mask][:, None], error[mask][:, None])
        return row

    cross = compare(refs["volume"], shown["volume"], "lattice", "reference_error")
    rows = {}
    with np.load(folder / "volume.npz") as data:
        for n in LEVELS:
            with np.load(folder / f"{n}.npz") as other:
                values = {"volume": read_rgb(data, f"spp{n}", shape), "lattice": read_rgb(other, "A", shape)}
            for k, rgb in values.items():
                tag = f"{k}{n}"
                mapped = display(rgb)
                images[tag] = png(mapped, folder / f"{tag}.png")
                own = compare(rgb, mapped, k, tag + "_own")
                other = compare(rgb, mapped, "lattice", tag + "_lattice") if k == "volume" else own
                rows[tag] = dict(spp=n, method=k, total_ms=n*ms[k], own=own, lattice=other)
    if "budget_spp" in meta:
        with np.load(folder / "budget.npz") as prefixes:
            for n in set(meta["budget_spp"]).difference((*LEVELS,0)):
                rgb = read_rgb(prefixes,f"spp{n}",shape)
                tag = f"lattice{n}"
                mapped = display(rgb)
                images[tag] = png(mapped, folder/f"{tag}.png")
                own = compare(rgb, mapped, "lattice", tag+"_own")
                rows[tag] = dict(spp=n,method="lattice",total_ms=n*ms["lattice"],own=own,lattice=own)
    stats = dict(meta=meta, levels=LEVELS, reference_spp=spp, gpu_ms=ms, speedup=ms["lattice"]/ms["volume"],
                 coverage=cover, object_pixels=int(mask.sum()), reference_difference=cross, rows=rows)
    return stats, images


def report(folder=DEFAULT):
    stats, images = collect(folder)
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    data = json.dumps(dict(stats=stats, images=images), ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).replace("<", "\\u003c")
    (folder / "report.html").write_text(PAGE.replace("/*DATA*/", data), encoding="utf-8")
    print("GPU ms", stats["gpu_ms"], "Lattice / Macrofacet", stats["speedup"])
    print("High-spp model difference", stats["reference_difference"])
    for name, row in stats["rows"].items():
        print(name, "PSNR (own, lattice)", row["own"]["tm_psnr_db"], row["lattice"]["tm_psnr_db"])
    print(folder / "report.html")


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dragon · Macrofacet 与 Lattice GPIS</title>
<style>
*{box-sizing:border-box}
body{background:#101519;color:#edf2f7;max-width:1340px;margin:auto;padding:24px;font:14px/1.6 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
header,nav,nav div,figcaption,.facts{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,figcaption{justify-content:space-between}
h1,h2{font-size:23px;line-height:1.4;margin:0;font-weight:600}h2{font-size:18px;margin-top:24px}
small,p,th,header span,.facts{color:#b2c1c9}p{margin:8px 0}strong{color:#8edac4}
.facts{gap:8px 24px;padding:12px 0;border-bottom:1px solid #35434a}
nav{gap:9px 24px;margin-block:14px}button{cursor:pointer;font:inherit;color:inherit;background:#1c252b;border:1px solid #405058;border-radius:5px;padding:5px 11px}
button:hover{border-color:#8edac4}button[aria-pressed=true]{color:#101519;background:#8edac4}
#frames,#signals{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:10px 0}
figure{background:#1b242a;margin:0;border-radius:6px;overflow:hidden}figcaption{padding:6px 10px}.view{overflow:hidden;position:relative;background:#000}
img{display:block;position:absolute}.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}tr{border-bottom:1px solid #314048}th,td{padding:6px 10px}
th:first-child,td:first-child{text-align:left}th{font-weight:500}.active{background:#1c322f}
@media(max-width:740px){body{padding:13px}#frames,#signals{grid-template-columns:1fr}}
</style>
<header><h1>Dragon　<strong>Macrofacet</strong> 与 Lattice GPIS</h1><span id="size"></span></header>
<div class="facts" id="facts"></div>
<nav><div id="level"></div><div id="mode"></div><div id="crop"></div><div id="region"></div><div id="target"></div></nav>
<p id="budget"></p>
<section id="frames"></section>
<h2>低采样图像误差与耗时</h2>
<p>各自参考衡量每种方法接近自身高采样结果的程度。统一使用 Lattice 参考时，Macrofacet 的误差还包含两种输运模型的差异。</p>
<div class="scroll"><table>
<thead><tr><th>方法</th><th>SPP</th><th>各自参考 PSNR ↑</th><th>各自参考 MAE ↓</th><th>各自参考 HDR RMSE ↓</th><th>Lattice 参考 PSNR ↑</th><th>累计 GPU ms</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p id="scope"></p>
<h2>高采样图像之间的差异</h2>
<p id="difference"></p>
<section id="signals"></section>
<p>解析消光和相函数近似会改变输运模型。两张高采样图都保留有限路径采样噪声，单次差值无法单独测出模型偏差。误差图将显示域 RGB 的逐通道绝对差放大 4 倍。</p>
<p>所有图像使用相同的 Reinhard 映射和 1/2.2 次幂。PSNR（dB）和 MAE 在量化前的显示域计算，HDR RMSE 使用线性 RGB。累计 GPU 时间按单帧 1 spp 时间乘以采样数估算。</p>
<script>
const {stats:s,images}=/*DATA*/;
const $=id=>document.getElementById(id), names={lattice:'Lattice GPIS',volume:'Macrofacet'};
names.volume += s.meta.phase==='ggx'?' · GGX':' · 理想导体';
document.querySelector('h1 strong').textContent=names.volume;
document.title='Dragon · '+names.volume+' 与 Lattice GPIS';
const f=(n,d=2)=>Number.isFinite(+n)?Number(n).toFixed(d):'∞';
const options={level:['1 spp','4 spp','16 spp','高采样'],crop:['全景','龙头','躯干亮区'],region:['全图指标','主体指标'],target:['各自参考','Lattice 参考']};
if(s.meta.budget_spp)options.mode=['同采样数','同 GPU 预算'];
const state={level:3,crop:0,region:0,target:0,mode:0};
for(const [id,labels] of Object.entries(options)){
  labels.forEach((label,i)=>{
    const button=document.createElement('button');
    button.textContent=label;
    button.onclick=()=>{state[id]=i;render()};
    $(id).append(button);
  });
}
function panel(parent,key,title,info){
  const card=document.createElement('figure');
  card.innerHTML='<figcaption><span>'+title+'</span><small>'+info+'</small></figcaption><div class="view"><img></div>';
  const view=card.querySelector('.view'),image=card.querySelector('img');
  view.style.aspectRatio=s.meta.width+'/'+s.meta.height;
  image.alt=title; image.src='data:image/png;base64,'+images[key];
  const [x,y,scale]=[[0,0,1],[.068,.135,3],[.31,.43,4]][state.crop];
  Object.assign(image.style,{width:100*scale+'%',left:-100*x*scale+'%',top:-100*y*scale+'%',imageRendering:scale>1?'pixelated':'auto'});
  $(parent).append(card);
}
function render(){
  for(const id of Object.keys(options))
    [...$(id).children].forEach((b,i)=>b.setAttribute('aria-pressed',i===state[id]));
  const region=r=>state.region?r.object:r, n=s.levels[state.level];
  const count=(k,m)=>state.mode && k==='lattice'?s.meta.budget_spp[s.levels.indexOf(m)]:m;
  $('budget').textContent=state.mode?'按 Macrofacet 每档的追踪时间确定预算。Lattice 使用预算内的最大整数采样数。'+
      (n?'当前预算 '+f(n*s.gpu_ms.volume)+' ms。':'高采样图固定，切换后下表会更新。'):'两种方法按相同采样数比较。';
  $('target').style.display=n?'flex':'none';
  for(const id of ['frames','signals','rows'])$(id).replaceChildren();
  for(const k of ['lattice','volume']){
    const spp=n?count(k,n):s.reference_spp[k];
    if(!spp)continue;
    panel('frames',n?k+spp:k,names[k],spp+' spp');
  }
  if(n)for(const k of ['lattice','volume']){
    const cross=state.target && k==='volume', ref=cross?'lattice':'own';
    if(!count(k,n))continue;
    const tag=k+count(k,n),row=region(s.rows[tag][ref]);
    panel('frames',tag+'_'+ref,names[k]+(cross?' 对 Lattice 参考':' 对自身参考')+' · 误差 ×4',f(row.tm_psnr_db)+' dB');
  }
  for(const m of s.levels)for(const k of ['lattice','volume']){
    const spp=count(k,m);
    if(!spp)continue;
    const row=s.rows[k+spp],a=region(row.own),b=region(row.lattice),tr=$('rows').insertRow();
    if(m===n)tr.className='active';
    for(const value of [names[k],spp,f(a.tm_psnr_db),f(a.tm_mae,5),f(a.hdr_rmse,4),f(b.tm_psnr_db),f(row.total_ms)])
      tr.insertCell().textContent=value;
  }
  const c=region(s.reference_difference);
  $('difference').textContent='跨模型 PSNR '+f(c.tm_psnr_db)+' dB，MAE '+f(c.tm_mae,5)+'，HDR RMSE '+f(c.hdr_rmse,4)+'。';
  $('scope').textContent=(state.region?'主体取'+('lattice' in s.coverage?'任一模型':' Macrofacet ')+'覆盖率至少 50% 的 '+s.object_pixels+' 个像素。':'当前统计全部像素。')+'局部放大只改变预览。';
  panel('signals','reference_error','高采样图绝对差 ×4',f(c.tm_psnr_db)+' dB');
  panel('signals','volume_coverage','Macrofacet 覆盖率','全图平均 '+f(100*s.coverage.volume)+'%');
  if('lattice' in s.coverage){
    panel('signals','coverage_error','覆盖率绝对差 ×4','全图 MAE '+f(s.coverage.mae,5));
    panel('signals','lattice_coverage','Lattice 覆盖率','全图平均 '+f(100*s.coverage.lattice)+'%');
  }
}
$('size').textContent=s.meta.width+' × '+s.meta.height+'　·　'+s.meta.timing_frames+' 帧 GPU 中位数';
$('signals').after(Object.assign(document.createElement('p'),{textContent:
  '覆盖率由体积首碰计数求得，Macrofacet '+s.meta.volume_coverage_samples+' spp，Lattice '+s.meta.lattice_coverage_samples+' spp。'+
  (s.meta.phase==='ggx'?'双方使用相同的金属度与粗糙度 BSDF，体积法从局部可见法线分布采样。':
   'Macrofacet 在此使用理想导体相函数，Lattice 使用原始 GGX。两张图之间同时存在材质与输运差别。')}));
$('facts').innerHTML='<span>Lattice GPIS　'+f(s.gpu_ms.lattice)+' ms / spp</span><span>Macrofacet　'+f(s.gpu_ms.volume)+' ms / spp</span><span>耗时比 Lattice ÷ Macrofacet　<strong>'+f(s.speedup)+'×</strong></span>';
render();
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    report(parser.parse_args().root)
