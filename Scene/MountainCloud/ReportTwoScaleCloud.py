"""Build an offline, interactive comparison of per-voxel cloud transmission.

Run after generating filtered_fit.npz and raw_fit.npz. No renderer required.
"""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "build/sunrise/two-scale"
MODELS = {"mean": "平均密度", "exp": "拟合指数", "single": "单核", "equal": "双核 · 等方差",
          "dual": "双核 · 自由权重", "dualD": "双核 · 联合拟合 D",
          "singleD": "单核 · 联合拟合 D", "limited": "双核 · 受限",
          "limitedD": "受限双核 · 联合拟合 D", "fixedD": "固定尺度 · 联合拟合 D"}
SOURCES = {"filtered": "预过滤云", "raw": "未预过滤云"}
SHAPE = (32, 6, 35)  # z, y, x


def rmse(diff):
    return 100. * np.sqrt(np.mean(np.square(diff)))


def isotropic_avg(x, mask):
    """Give every valid axis and both signs equal weight in each voxel."""
    count = mask.sum(-1).clip(min=1)
    if x.ndim > mask.ndim:  # Collapse the two signs at a given distance.
        return np.where(mask[..., None], x.mean(-2), 0.).sum(-2) / count[..., None]
    return np.where(mask, x, 0.).sum(-1) / count


def metrics(truth, mask, models):
    # Apply the same mask to predictions, both reference directions and bounds.
    # A single isotropic prediction per voxel is repeated for all valid axes.
    t = truth[mask][..., 1:]
    d = truth[..., 0, -1] - truth[..., 0, 8] * truth[..., 1, 8]
    gap = d[mask]
    i = np.where(mask)[0]
    avg = isotropic_avg(truth, mask)[i]
    rows = []
    for key, samples in models.items():
        curve = samples[i]
        pred = curve[:, -1] - curve[:, 8]**2
        rows.append((MODELS[key], rmse(curve[:, None, 1:] - t), rmse(curve[:, 1:] - avg[:, 1:]),
                     rmse(curve[:, -1] - t[:, 0, -1]), 100.*pred.mean(), rmse(pred - gap)))
    floor = ("各向同性下界", rmse(avg[:, None, 1:] - t), 0., rmse(avg[:, -1] - t[:, 0, -1]),
             None, rmse(isotropic_avg(d, mask)[i] - gap))
    return rows, floor, 100.*gap.mean()


def table(name, truth, mask, models):
    rows, floor, d = metrics(truth, mask, models)
    best = {j: min(row[j] for row in rows) for j in (1, 2, 3, 5)}
    html = [f'<article><h3>{SOURCES[name]}</h3><small>{len(truth):,} 个粗体素，{mask.sum():,} 组体素与轴向组合。'
            f'参考 D 均值 {d:+.3f} 个百分点。</small>',
            '<div class="scroll"><table><thead><tr><th>方法</th><th>T 曲线<br>RMSE</th><th>方向平均 T<br>RMSE</th><th>终点 T<br>RMSE</th>'
            '<th>D<br>均值</th><th>D<br>RMSE</th></tr></thead><tbody>']
    for row in [*rows, floor]:
        html.append(f'<tr><td>{row[0]}</td>')
        for j, v in enumerate(row[1:], 1):
            val = "—" if v is None else f"{v:+.3f}" if j == 4 and abs(v) >= .0005 else f"{abs(v):.3f}"
            emph = row is not floor and j in best and v == best[j]
            html.append(f'<td><b>{val}</b></td>' if emph else f'<td>{val}</td>')
        html.append('</tr>')
    html.append('</tbody></table></div></article>')
    return ''.join(html)


def packed(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def extra_tables(root):
    with (root / "metrics.csv").open(encoding="utf8", newline="") as stream:
        rows = {(r["source"], r["split"], r["method"]): r for r in csv.DictReader(stream)}

    def panels(split, fields):
        parts = ['<div class="grid">']
        for name, source in SOURCES.items():
            parts.append(f'<article><h3>{source}</h3><div class="scroll"><table><thead><tr><th>方法</th>')
            parts += [f'<th>{label}</th>' for label in fields.values()]
            parts.append('</tr></thead><tbody>')
            for method, title in MODELS.items():
                row = rows[name, split, method]
                if not row[next(iter(fields))]:
                    continue
                parts.append(f'<tr><td>{title}</td>')
                for key in fields:
                    value = float(row[key])
                    if key == 'D_pp' and abs(value) < 0.0005:
                        value = 0.
                    parts.append(f'<td>{value:.3f}</td>')
                parts.append('</tr>')
            parts.append('</tbody></table></div></article>')
        return "".join(parts) + "</div>"

    leave = panels("leave_axis", {"T_pp": "T 曲线<br>RMSE", "end_pp": "终点 T<br>RMSE",
                                  "D_pp": "D<br>均值", "D_RMSE_pp": "D<br>RMSE", "strong_D_RMSE_pp": "强相关 D<br>RMSE"})
    budget = panels("all", {"both_pct": "启用双核<br>占比 (%)", "median_ellS": "ℓS<br>中位数",
                            "avg_intervals": "每格<br>平均区间数", "avg_coefficients_per_knot": "每节点<br>平均系数个数"})
    return f"""<details><summary>留出整轴验证 · 仅用其余两轴拟合</summary>
<p>依次拿掉一个轴的正反向全部样本，用另两个轴的透射率拟合，再对留出的轴评分。平均密度组直接使用已知的体平均值。下表汇总三折结果，单位为百分点。强相关子集选取验证参考 D 大于 5 个百分点的体素和轴向组合。</p>
{leave}</details>
<details><summary>参数与理论计算量 · 三轴联合拟合</summary>
<p>只统计至少有一个有效轴的粗体素。每节点的系数个数按两个核各自支撑范围估计。相邻格点会共享噪声，提前命中还会减少遍历量。实际性能需要用渲染器计时。</p>
{budget}</details>"""


def dataset(name, root):
    with np.load(root / f"{name}_fit.npz") as p:
        mask = p["mask"].astype(bool)
        truth = p["truth"].astype(float)
        if mask.shape != (*SHAPE, 3) or truth.shape != (*SHAPE, 3, 2, 17) or not mask.any():
            raise ValueError(f"{name} needs [z,y,x,axis,sign,distance] samples and a nonempty axis mask")
        active = mask.any(-1)
        indices = np.flatnonzero(active)
        truth, mask = truth[active], mask[active]
        models = {key: p[key][active].astype(float) for key in MODELS}
        if not np.isfinite(truth[mask]).all():
            raise ValueError(f"{name} contains missing reference samples")
        for key, arr in models.items():
            if arr.shape != (len(indices), 17) or not np.isfinite(arr).all():
                raise ValueError(f"Missing {key} curves in {name}")
        params = {key: packed(p[f"param_{key}"][active], "<f4") for key in MODELS if f"param_{key}" in p}
    # Store only active voxels. Compute all metrics before encoding display data.
    curves = np.concatenate((truth.reshape(len(indices), 6, 17), np.stack(list(models.values()), axis=1)), axis=1)
    valid = (mask * [1, 2, 4]).sum(axis=1)
    sets = dict(ids=indices.tolist(), valid=valid.tolist(), curves=packed(curves, "<f4"), params=params)
    return sets, table(name, truth, mask, models)


def report(root):
    data, tables = {}, []
    for name in SOURCES:
        data[name], html = dataset(name, root)
        tables.append(html)
    return (PAGE.replace("__TABLES__", "".join(tables)).replace("__HOLDOUT__", extra_tables(root))
            .replace("__NAMES__", json.dumps(MODELS, ensure_ascii=False))
            .replace("__DATA__", json.dumps(data, separators=(",", ":"))))


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>双尺度 GPIS · Disney 云降采样</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
:root{color:#162f42;background:#f4f7f8;font:16px/1.65 system-ui,sans-serif}
body{max-width:1250px;margin:0 auto;padding:2rem 2.6%;font-variant-numeric:tabular-nums}
h1,h2,h3,figure,p{margin:0}h1{font-size:clamp(25px,3vw,33px)}h2{margin-top:28px;font-size:21px}h3{font-size:17px}
p{margin:.35rem 0}small,.note,figcaption{color:#496174;font-size:14px}
.grid,.maps{display:grid;gap:14px;margin:.85rem 0;grid-template-columns:repeat(2,minmax(0,1fr))}
article,section{background:#fff;border-radius:12px;border:1px solid #dae4ea;padding:16px;min-width:0}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;margin-top:.6rem}
td,th{padding:6px;text-align:right;border-bottom:1px solid #e3e9eb}td:first-child,th:first-child{text-align:left}
th{background:#eff4f6;line-height:1.3}b{color:#007666}
article tr:last-child td{background:#f2f4f6;color:#496174}
details article tr:last-child td{background:#fff;color:inherit}
details{margin-top:12px}summary{font-weight:650;color:#126760;cursor:pointer}
section{margin-top:.7rem}.maps{grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.controls,.scale{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
button,select{background:white;padding:6px 10px;border:1px solid #b9c9d1;border-radius:6px;font:inherit;font-size:14px;cursor:pointer;color:#163950}
button:hover,select:hover{background:#e7f3f4;border-color:#00675e}
.controls label{font-size:14px}.bar{height:11px;flex:0 1 160px;border-radius:4px;border:1px solid #cedbe2}
canvas{width:100%;display:block;image-rendering:pixelated;cursor:crosshair;background:#eef3f5;aspect-ratio:35/32}
canvas:focus-visible{outline:2px solid #0a6173}figcaption{display:flex;justify-content:space-between;font-weight:600;padding:5px 0}
svg{display:block;width:100%;font-size:13px;fill:#536b79}
#legend{font-size:14px;gap:6px 15px}#legend i{display:inline-block;width:17px;height:3px;vertical-align:middle;margin-right:4px}
#location{margin:1.2rem 0 .35rem;font-weight:650;font-size:17px}
#legend label{cursor:pointer}input{vertical-align:middle;accent-color:#136a6a}
@media(max-width:1010px){.grid{grid-template-columns:1fr}.maps{grid-template-columns:1fr 1fr}}
@media(max-width:520px){body{padding:14px 8px}section,article{padding:9px}table,figcaption{font-size:12px}.maps{gap:6px}.bar{flex-basis:105px}}
</style></head>
<body>
<small>SUNRISE　/　离线首碰统计实验</small>
<h1>用双尺度 GPIS 保留云内的透射率相关性</h1>
<p>将 Disney 云中 16³ 个细格合并为一个宽 0.336 的粗体素。沿同一束平行子射线，把粗体素分成前后两半，测量整段透射率与两半平均透射率乘积的差。</p>
<p><strong>D = T<sub>AB</sub> − T<sub>A</sub> T<sub>B</sub></strong>　D 为正时，独立相乘低估了整段透射率。单一指数模型给出 D = 0。这里比较每个粗体素内的直射传输，未计算跨体素传播、多次散射或完整光照。</p>

<h2>各向同性拟合误差</h2>
<p class="note">单位均为百分点，绿色粗体为模型中该列最小误差。T 曲线 RMSE 覆盖正反两个方向的 16 个非零距离，方向平均 T 先在每个粗体素内平均有效方向的曲线，再按有效轴数加权。终点和 D 每轴只计一次。用拟合样本的终点透射率筛选 5% 至 95% 的体素与轴向组合，用更密的参考样本和独立 GP 轨迹评分。</p>
<div class="grid">__TABLES__</div>
<p class="note">同一粗体素的各向同性模型须在不同方向给出同一条曲线。下界对每个粗体素内参与评分的方向分别求参考 T、D 的平均值，给出每一列可达到的最低误差。不同列的最优值可能无法由同一模型同时达到。</p>
__HOLDOUT__

<h2>逐格对照</h2>
<p class="note">每方格代表一个粗体素，灰色格不参与所选轴的统计。图中 X 向右、Z 向下。切换切片或单击有颜色的格子，可检查对应的正反向透射率、分段相关性和拟合参数。</p>
<section>
<div class="controls">
<select id="source" aria-label="密度数据"><option value="filtered">预过滤云</option><option value="raw">未预过滤云</option></select>
<label>射线轴 <select id="axis"><option>X</option><option>Y</option><option>Z</option></select></label>
<label>Y 层 <select id="layer"></select></label>
<select id="view" aria-label="对照量"><option value="gap">半程 D</option><option value="full">整段 T</option>
<option value="error">D 绝对误差</option><option value="rmse">T 曲线 RMSE</option></select>
<label>第二图 <select id="baseline"></select></label>
</div>
<div class="maps" id="maps"></div>
<div class="scale note" id="scale"></div>
<p id="location" aria-live="polite"></p>
<div class="controls"><span class="note">按本组所有有效格的参考 D 选择</span>
<button id="median">中位数</button><button id="high">90 分位</button><button id="max">最大值</button></div>
<p class="note">初始示例取最接近参考 D 第 90 分位的体素和轴向，选择过程不使用任何拟合结果。</p>
<div id="legend" class="controls"></div>
<div class="grid" id="plots"></div>
<div class="scroll"><table id="local"></table></div>
<p class="note">上表为所选粗体素的独立验证值。u = μ/σ，ℓ<sub>S</sub>、ℓ<sub>L</sub> 是短核与长核的世界相关长度，w<sub>L</sub> 是长核的方差占比。左图的正反向距离均从各自入射面开始量。右图按正方向离入射面的距离 s 切分，计算 T(L) − T<sub>+</sub>(s)T<sub>−</sub>(L−s)，L = 0.336。</p>
</section>
<h2>实验范围</h2>
<p>每个轴向用 16 × 16 条平行子射线生成拟合目标，在同一片区域另用每个细格面 2 × 2 个高斯积分点复核。拟合与验证共用粗格和轴向，表格反映更密参考采样及独立 GP 轨迹下的误差。它不代表新视角或其他云资产上的泛化误差。</p>
<p>平均密度组对粗体素平均密度使用指数衰减。拟合指数组和各 GPIS 组拟合透射率曲线。双核的两个独立高斯分量共享一个均值场，等方差组固定 w<sub>L</sub> = 0.5，自由权重组可调整占比并允许退化为单核。联合组在曲线均方误差上再加半程 D 的平方误差。</p>
<p>一维格距等于短相关长度的 0.5 倍。受限组每块最多 104 个格距，长短相关长度之比至多 16。其余双核组每块最多 256 个格距，比例至多 128。两组搜索都限制最长相关长度不超过粗体素宽度。</p>
<p>固定尺度组使用 ℓS = 0.021 和 ℓL = 0.336，每块 32 个格距，只拟合归一化均值和方差占比。每组都以正侧格点为起点，两个分量的场值和斜率先相加，再检查同一条三次曲线的最小值。LUT 按均值和距离插值。独立随机序列用于复测拟合后的参数。</p>
<script>
"use strict";
const names=__NAMES__, data=__DATA__;
const $=id=>document.getElementById(id), keys=Object.keys(names), size=35*6*32;
const colors=["#143c5a","#527f97","#8097a4","#8063ae","#bf591b","#a99440","#00806d","#d13566","#625040","#3748c2","#688319","#ba39b2"];
const labels=["参考正向","参考反向",...Object.values(names)];
const unpack=s=>new Float32Array(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
for (const entry of Object.values(data)) {
    entry.curves=unpack(entry.curves);
    for (const key in entry.params) entry.params[key]=unpack(entry.params[key]);
    entry.lookup=new Int32Array(size).fill(-1);
    entry.ids.forEach((n,i)=>entry.lookup[n]=i);
}
const src=() => data[$("source").value];
const axis=() => $("axis").selectedIndex;
const layer=() => $("layer").selectedIndex;
const good=(i,a)=>i>=0 && !!(src().valid[i] & (1<<a));
const lookup=(x,y,z)=>src().lookup[(z*6+y)*35+x];
const dec=(x,n=2)=>Number.isFinite(x) ? x.toFixed(n) : "—";
const seq=n=>Array.from({length:n},(_,i)=>i);
let selected=-1;
function curves(i,m,a) {
    const start=(i*(6+keys.length)+(m<0?2*a:6+m))*17;
    const x=src().curves.subarray(start,start+17);
    const y=m<0?src().curves.subarray(start+17,start+34):x;
    const d=seq(17).map(k=>x[16]-x[k]*y[16-k]);
    return {x,y,d};
}
function errors(r,v) {
    let sum=0;
    for(let k=1;k<=16;k++)sum+=(r.x[k]-v.x[k])**2+(r.y[k]-v.y[k])**2;
    return Math.sqrt(sum/32);
}
function nearest(p) {
    const order=[];
    src().ids.forEach((_,i)=>{
        for(let a=0;a<3;a++)if(good(i,a))order.push([curves(i,-1,a).d[8],i,a]);
    });
    order.sort((a,b)=>a[0]-b[0]);
    const [,i,a]=order[Math.round(p*(order.length-1))];
    selected=i;
    $("axis").selectedIndex=a;
    $("layer").selectedIndex=Math.floor(src().ids[i]/35)%6;
    redraw();
}
function selectSlice() {
    if(!good(selected,axis()) || Math.floor(src().ids[selected]/35)%6!==layer()){
        const pool=[];
        src().ids.forEach((n,i)=>{
            if(Math.floor(n/35)%6===layer() && good(i,axis()))pool.push([curves(i,-1,axis()).d[8],i]);
        });
        pool.sort((a,b)=>a[0]-b[0]);
        selected=pool.length ? pool[Math.round(.9*(pool.length-1))][1] : -1;
    }
    redraw();
}
const gradient=(a,b,t)=>"rgb("+a.map((u,j)=>Math.round(u+(b[j]-u)*t)).join(",")+")";
function tint(t) {
    const q=Math.min(1,Math.max(0,t));
    const white=[254,249,231],blue=[29,61,112],teal=[55,177,164];
    if($("view").value==="gap")
        return q<.5 ? gradient([179,61,47],white,2*q) : gradient(white,[0,104,98],2*q-1);
    return q<.5?gradient(blue,teal,2*q):gradient(teal,white,2*q-1);
}
function maps(){
    const view=$("view").value, gap=view==="gap", full=view==="full";
    const lo=gap?-.10:0, hi=gap ? .10 : full ? 1 : .15;
    const ms=[-1,+$("baseline").value,4,5], a=axis();
    const canvases=$("maps").querySelectorAll("canvas");
    for(const [j,m] of ms.entries()){
        const canvas=canvases[j], c=canvas.getContext("2d"), ref=m===-1;
        const title=ref ? "细网格参考" : labels[m+2];
        const measure=i=>{
            const r=curves(i,-1,a), v=ref?r:curves(i,m,a);
            return gap?v.d[8]:full?v.x[16]:view==="error"?Math.abs(v.d[8]-r.d[8]):errors(r,v);
        };
        const name=title+(ref&&!gap&&!full?" · 误差为零":"");
        const value=selected<0?"":dec(100*measure(selected))+(full?"%":" pp");
        canvas.previousElementSibling.innerHTML="<span>"+name+"</span><span>"+value+"</span>";
        canvas.setAttribute("aria-label",name);
        c.fillStyle="#e1e8eb";
        c.fillRect(0,0,canvas.width,canvas.height);
        for(let z=0;z<32;z++)for(let x=0;x<35;x++){
            const i=lookup(x,layer(),z);
            if(!good(i,a))continue;
            c.fillStyle=tint((measure(i)-lo)/(hi-lo));
            c.fillRect(x*16,z*16,16,16);
            if(i===selected){
                c.strokeStyle="#121e31"; c.lineWidth=6; c.strokeRect(x*16+2,z*16+2,12,12);
                c.strokeStyle="#fff"; c.lineWidth=2; c.strokeRect(x*16+2,z*16+2,12,12);
            }
        }
    }
    const unit=full?"%":" pp";
    $("scale").innerHTML=(lo*100)+unit+'<span class="bar" style="background:linear-gradient(90deg,'+
        [tint(0),tint(.5),tint(1)].join(",")+')"></span>'+(hi*100)+unit+
        (gap?"　橙色为负，青色为正，中心为零。":"　深蓝为低值，浅黄为高值。")+(full?"":"色标外的数值以端点颜色显示。");
}
function chart(title,series,gap){
    const vals=series.flatMap(([j,data])=>Array.from(data));
    const lo=gap?Math.min(-.01,...vals):Math.max(0,Math.floor((Math.min(1,...vals)-.02)*10)/10);
    const hi=gap?Math.max(.01,...vals):1;
    const x=k=>63+430*k/16, y=t=>205-185*(t-lo)/(hi-lo);
    let html='<figure><strong>'+title+'</strong><svg viewBox="0 0 510 252" role="img" aria-label="'+title+'">';
    for(let j=0;j<=4;j++){
        const t=lo+(hi-lo)*j/4;
        html+='<path d="M63 '+y(t)+'h430" stroke="#dce6e7"/><text x="54" y="'+(y(t)+4)+'" text-anchor="end">'+dec(100*t,gap?2:1)+'</text>';
        html+='<text x="'+x(4*j)+'" y="223" text-anchor="middle">'+dec(.084*j,3)+'</text>';
    }
    if(gap)html+='<path d="M63 '+y(0)+'h430" stroke="#9faeb9"/>';
    html+='<path d="M278 20v185" stroke="#97a2ac" stroke-dasharray="3 3"/>';
    for(const [j,array] of series){
        const pts=Array.from(array,(v,k)=>x(k)+","+y(v)).join(" ");
        const dash=j===1?"4 4":j===2||j===3?"8 4":"none";
        html+='<polyline fill="none" stroke-width="'+(j===0?3.2:2.2)+'" stroke="'+colors[j]+'" stroke-dasharray="'+dash+'" points="'+pts+'"/>';
    }
    return html+'<text x="278" y="246" text-anchor="middle">'+(gap?"切分位置 s":"传播距离")+'</text></svg></figure>';
}
function details(){
    if(selected<0){
        $("location").textContent="该切片和轴向没有参与评分的粗体素。可切换 Y 层或选择下方示例。";
        $("plots").innerHTML=$("local").innerHTML="";
        return;
    }
    const a=axis(), i=selected, n=src().ids[i], r=curves(i,-1,a);
    $("location").textContent="粗体素 ("+[n%35,layer(),Math.floor(n/210)].join(", ")+")　沿 "+ "XYZ"[a] +
        " 轴　参考半程 D = "+dec(r.d[8]*100,3)+" 个百分点";
    const enabled=j=>$("show"+j).checked;
    const paths=[], ds=[];
    if(enabled(0)) {paths.push([0,r.x]);ds.push([0,r.d]);}
    if(enabled(1)) paths.push([1,r.y]);
    let html="<thead><tr>"+["方法","前半 T (%)","后半 T (%)","整段 T (%)","D (pp)","曲线 RMSE (pp)","u","ℓS","ℓL","wL"].map(t=>"<th>"+t+"</th>").join("")+"</tr></thead><tbody>";
    for(let m=-1;m<keys.length;m++){
        const v=m<0?r:curves(i,m,a);
        if(m>=0 && enabled(m+2)) {paths.push([m+2,v.x]);ds.push([m+2,v.d]);}
        const p=src().params[keys[m]], j=4*i;
        const info=[m<0?"参考":labels[m+2],...([v.x[8],v.y[8],v.x[16],v.d[8]].map(t=>dec(100*t,3))),
                m<0?"—":dec(errors(r,v)*100,3),...seq(4).map(k=>p && !(p[j+3]===0&&k===2)?dec(p[j+k],k===1||k===2?5:3):"—")];
        html+="<tr>"+info.map(t=>"<td>"+t+"</td>").join("")+"</tr>";
    }
    $("plots").innerHTML=chart("首碰生存曲线 T (%)",paths,false)+chart("切分相关性 D (百分点)",ds,true);
    $("local").innerHTML=html+"</tbody>";
}
function redraw(){maps();details();}
$("layer").innerHTML=seq(6).map(y=>"<option>"+y+"</option>").join("");
$("baseline").innerHTML=[2,3,0,1,6,7,8,9].map(j=>'<option value="'+j+'">'+labels[j+2]+'</option>').join("");
$("maps").innerHTML='<figure><figcaption></figcaption><canvas width="560" height="512"></canvas></figure>'.repeat(4);
$("maps").querySelectorAll("canvas").forEach(canvas=>{
    canvas.onclick=e=>{
        const r=canvas.getBoundingClientRect(), x=Math.floor(35*(e.clientX-r.left)/r.width), z=Math.floor(32*(e.clientY-r.top)/r.height);
        const i=lookup(x,layer(),z);
        if(good(i,axis())){selected=i;redraw();}
    };
});
$("legend").innerHTML=labels.map((label,j)=>'<label><input id="show'+j+'" type="checkbox" '+
    ([0,1,4,6,7].includes(j)?"checked":"")+'><i style="background:'+colors[j]+'"></i>'+label+'</label>').join("");
$("legend").onchange=details;
$("axis").onchange=$("layer").onchange=selectSlice;
$("source").onchange=$("high").onclick=()=>nearest(.9);
$("median").onclick=()=>nearest(.5);
$("max").onclick=()=>nearest(1);
$("baseline").onchange=$("view").onchange=maps;
nearest(.9);
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    folder = parser.parse_args().folder
    output = folder / "report.html"
    output.write_text(report(folder), encoding="utf8")
    print(output)
