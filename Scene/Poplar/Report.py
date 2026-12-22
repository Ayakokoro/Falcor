"""Compare the 500³ voxel reference to both GPIS renderers in a portable HTML report."""
import argparse
import base64
import csv
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.spatial import ConvexHull


DEFAULT = Path(__file__).resolve().parents[2] / "build/Poplar"
VIEWS = {"front": 0, "oblique": 30}
LODS = (32, 16, 8)
METHODS = ("macro", "single", "dual")
HEAT = [(14, 23, 33), (48, 91, 138), (41, 166, 159), (253, 185, 101), (255, 246, 216)]
SCALES = {"radiance": .4, "T": .5, "normal": 1., "depth": .5}


def silhouette(width, degrees):
    """Pixels whose entire +/-1-pixel tent footprint intersects the projected unit cube."""
    s, c = np.sin(np.radians(degrees)), np.cos(np.radians(degrees))
    camera = 4. * np.array([s, 0., c])
    corners = np.indices((2, 2, 2)).reshape(3, -1).T - .5 - camera
    # Camera Y is up. Pixel rows increase downwards. Sensor height 24, focal length 72.
    projected = corners @ np.array([[c, 0., -s], [0., -1., 0.]]).T
    projected *= (width * 72. / 24. / (corners @ (-camera / 4.)))[:, None]
    y, x = np.indices((width, width)) - (width - 1.) / 2.
    region = np.ones(x.shape, dtype=bool)
    for a, b, d in ConvexHull(projected).equations:
        # Maximum signed distance over the square support of the tent filter.
        region &= a*x + b*y + d + abs(a) + abs(b) <= 0.
    if not region.any():
        raise ValueError("No interior pixels for this camera and resolution")
    return region


def read(path):
    with np.load(path, allow_pickle=False) as data:
        width, spp = int(data["width"]), int(data["spp"])
        if width < 4 or spp < 1:
            raise ValueError(f"Invalid sample count or resolution in {path}")
        values = dict(width=width, spp=spp)
        for key in ("hit", "normal", "depth", "radiance"):
            a = data[key].astype(np.float64)
            shape = (width, width) + ((3,) if key in ("normal", "radiance") else ())
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Expected finite {key} array of shape {shape} in {path}")
            values[key] = a
    p = values["hit"]
    if np.any((p < 0.) | (p > 1.)) or np.any(np.linalg.norm(values["normal"], axis=2) > p + 1.e-4):
        raise ValueError(f"Invalid hit probability or unweighted normals in {path}")
    if np.any((values["depth"] < 0.) | (values["depth"] > 5. * p + 1.e-4)):
        raise ValueError(f"Expected first distance multiplied by hit probability in {path}")
    values["distance"] = np.divide(values["depth"], p, out=np.zeros_like(p), where=p > 0.)
    return values


def png(x):
    """Inline a display-only RGB or RGBA PNG. All measurements use the raw arrays."""
    def chunk(kind, payload):
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    h, w, channels = x.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 6 if channels == 4 else 2, 0, 0, 0)
    pixels = np.rint(np.clip(x, 0., 1.) * 255.).astype(np.uint8)
    scan = b"".join(b"\0" + row.tobytes() for row in pixels)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scan)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def palette(x):
    p = np.clip(x, 0., 1.) * (len(HEAT) - 1)
    i = np.minimum(p.astype(int), len(HEAT) - 2)
    table = np.asarray(HEAT) / 255.
    return table[i] + (p-i)[..., None]*(table[i+1] - table[i])


def display(data):
    rgb = np.clip(data["radiance"], 0., 1.)
    p = data["hit"][..., None]
    return dict(
        radiance=png(np.where(rgb < .0031308, 12.92*rgb, 1.055*rgb**(1./2.4) - .055)),
        T=png(np.repeat(1. - p, 3, axis=2)),
        normal=png(.5*(data["normal"] + p)),
        depth=png(palette((data["distance"]-3.)/2.) * (p >= .5)),
    )


def measure(data, ref, roi):
    # Never condition the main normal error on the observed number of hits.
    p, q = data["hit"], ref["hit"]
    a, b = data["normal"], ref["normal"]
    na, nb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    diff = dict(T=np.abs(p-q), normal=np.linalg.norm(a-b, axis=2),
                depth=np.abs(data["distance"] - ref["distance"]),
                radiance=np.abs(data["radiance"] - ref["radiance"]).mean(axis=2))
    depth_mask = roi & (p >= .5) & (q >= .5)
    normal_mask = depth_mask & (na >= .25*p) & (nb >= .25*q)
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), np.sum(a*b, axis=2)))
    stats = dict(
        width=data["width"], spp=data["spp"], pixels=int(roi.sum()), mean_T_pct=100.*(1.-p[roi].mean()),
        T_mae_pp=100.*diff["T"][roi].mean(), normal_l2=diff["normal"][roi].mean(),
        angle_deg=angles[normal_mask].mean() if normal_mask.any() else None,
        angle_pixels=int(normal_mask.sum()),
        depth_mae=diff["depth"][depth_mask].mean() if depth_mask.any() else None,
        depth_pixels=int(depth_mask.sum()), rgb_mae=diff["radiance"][roi].mean(),
    )
    errors = {key: png(palette(d/SCALES[key]) * (depth_mask if key == "depth" else roi)[..., None])
              for key, d in diff.items()} if data is not ref else {}
    return stats, errors


def box_filter(data, factor):
    """Pool the linear, premultiplied measurements before taking ratios or displaying RGB."""
    w = data['width']//factor
    result = dict(width=w, spp=data['spp'])
    for key in ('hit', 'depth', 'normal', 'radiance'):
        x = data[key]
        result[key] = x.reshape(w, factor, w, factor, *x.shape[2:]).mean(axis=(1, 3))
    p = result['hit']
    result['distance'] = np.divide(result['depth'], p, out=np.zeros_like(p), where=p > 0.)
    return result


def report(folder):
    rows, images, pooled, low = [], {}, {}, []
    for view, angle in VIEWS.items():
        ref = read(folder/f"ref-{view}.npz")
        roi = silhouette(ref["width"], angle)
        images[view] = {}
        pooled[view] = {}
        for method, lod in [("ref", 500)] + [(m, n) for n in LODS for m in METHODS]:
            tag = "ref" if method == "ref" else f"{method}-{lod}"
            data = ref if tag == "ref" else read(folder/f"{tag}-{view}.npz")
            if data["width"] != ref["width"]:
                raise ValueError(f"Resolution mismatch for {tag} and ref in {view}")
            stats, errors = measure(data, ref, roi)
            row = dict(view=view, method=method, lod=lod, **stats)
            rows.append(row)
            images[view][tag] = dict(stats=row, maps=display(data), errors=errors)
            if ref['width'] == 160 and method != 'ref':
                factor = 128 // lod
                coarse = box_filter(ref, factor)
                mask = roi.reshape(coarse['width'],factor,coarse['width'],factor).all(axis=(1,3))
                group = pooled[view].setdefault(lod, {})
                for key, label, index, a in [('ref','ref',500,coarse), (tag,method,lod,box_filter(data, factor))]:
                    if key in group:
                        continue
                    stats, errors = measure(a, coarse, mask)
                    row = dict(view=view, method=label, lod=index, **stats)
                    low.append(dict(pool=factor, **row))
                    group[key] = dict(stats=row, maps=display(a), errors=errors)
    with (folder/"metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if low:
        with (folder/"pixel-scale.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(low[0]))
            writer.writeheader()
            writer.writerows(low)
    payload = dict(images=images, pooled=pooled if low else None, levels=LODS, methods=METHODS, scales=SCALES, colors=HEAT)
    (folder/"report.html").write_text(PAGE.replace("__DATA__", json.dumps(payload, allow_nan=False)), encoding="utf-8")
    print(folder/"report.html", folder/"metrics.csv", sep="\n")


PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>杨木微 CT · GPIS 跨分辨率渲染对比</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#f4f2ec;--muted:#adbdc4;--accent:#85e3cc;--line:#344653;--panel:#1a2934}
body{margin:auto;max-width:1520px;padding:24px 32px;color:var(--ink);background:#111b24;font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p,figure{margin:0}h1{font-size:28px}h2{font-size:18px}small,p,footer{color:var(--muted)}small{font-size:13px}
.row,nav,figcaption,.controls,.buttons{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
.row,figcaption{justify-content:space-between}
header{padding-bottom:14px;border-bottom:1px solid var(--line)}header small{font-size:12px;letter-spacing:.12em;color:#dfbd91}
nav{margin:16px 0 10px;gap:14px}.buttons{background:#243543;border-radius:8px;gap:0;overflow:hidden}
button{border:none;background:none;color:inherit;padding:7px 13px;font:inherit;font-size:14px;cursor:pointer}
button:hover{background:#304659}button:focus-visible{outline:2px solid white;outline-offset:-3px}
button[aria-pressed=true]{background:var(--accent);color:#12202a;font-weight:600}
.controls{margin-left:auto}label{cursor:pointer;white-space:nowrap}input{accent-color:var(--accent);margin-right:6px}
main{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:11px 0}
figure,section{border-radius:12px;background:var(--panel);border:1px solid #2a3d49;padding:12px}
figcaption{font-weight:600;margin:0 1px 9px}figcaption small{font-weight:400}
.frame{aspect-ratio:1;overflow:hidden;background:black;border-radius:4px;cursor:zoom-in}
img{display:block;width:100%;height:100%;image-rendering:pixelated}
main.zoom img{transform:scale(2.5)}main.zoom .frame{cursor:zoom-out}
.value{margin-top:9px;font-size:14px;color:var(--muted)}.value strong{color:var(--ink);font-size:17px;font-weight:600}
#bar{display:flex;gap:8px;align-items:center;white-space:nowrap;font-size:13px}
#ramp{height:8px;width:150px;border-radius:5px}
section{margin-top:16px;padding:15px 18px}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:14px;margin-top:8px}
th{font-size:13px;color:var(--muted);font-weight:500}td,th{border-bottom:1px solid var(--line);padding:6px 10px}
td:first-child,th:first-child{text-align:left}td:nth-child(2){font-weight:600}
tr.current{background:#243c46}td.highlight{color:var(--accent);font-weight:600}
tbody tr:hover{background:#314957}summary{cursor:pointer;font-weight:600}
details p{margin-top:10px;font-size:14px}footer{margin:13px 0;font-size:13px}a{color:var(--accent)}
@media(max-width:1030px){body{padding:18px}.controls{margin-left:0}main{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:580px){body{padding:10px}h1{font-size:22px}figure{padding:7px}main{gap:6px}button{padding:6px 8px}figcaption,.value{font-size:13px}.value strong{font-size:14px}section{padding:9px}}
</style>
<body>
<header class="row"><div><small>FALCOR　 /　 POPLAR　 /　 MICRO-CT</small>
<h1>杨木孔道在不同分辨率下的渲染</h1></div>
<p>原始扫描 500³　·　体素边长 1 μm　·　不透明木质壁</p></header>
<nav>
<div class="buttons" id="views" role="group" aria-label="视角"></div>
<div class="buttons" id="lod" role="group" aria-label="体素分辨率"></div>
<div class="buttons" id="modes" role="group" aria-label="渲染输出"></div>
<div class="controls"><label><input id="pool" type="checkbox">体素约一像素</label><label><input id="error" type="checkbox">绝对误差</label><label><input id="zoom" type="checkbox">同步放大</label></div>
</nav>
<div class="row"><small id="meaning"></small><span id="bar"><span id="low"></span><span id="ramp"></span><span id="high"></span></span></div>
<main id="cards"></main>
<div class="row"><small id="area"></small><small>点击图像可同步放大，移动指针查看局部。</small></div>
<section><div class="row"><h2 id="heading">误差对照</h2><small>浅色行对应上方图像，表中误差越小越好。均值在显示变换前统计。</small></div>
<div class="scroll"><table>
<thead><tr><th>方法</th><th>体素</th><th>spp</th><th>平均 T</th><th>T 误差 / 百分点</th><th>法线向量误差</th><th>平均夹角</th><th>距离 MAE</th><th>RGB MAE</th></tr></thead>
<tbody id="stats"></tbody></table></div></section>
<section><details><summary>参考、渲染设置与指标定义</summary>
<p>参考图直接沿 500³ 二值扫描逐体素求交。体素面法线与坐标轴对齐，切割边界也参与首碰。粗场的分辨率按体素数标注，每轴多一个节点，节点间采用三线性插值。三种方法分别拟合局部孔隙中的直线通行概率。实际渲染的主射线从扫描范围外出发，还要穿过物体边界。</p>
<p>Macrofacet 使用固定上界 Delta Tracking。各核的 Lattice 格距取当前射线方向上相关长度保守下界的一半。双核的长短相关长度比为 16，方差各占一半。统计裁剪阈值为 3σ。</p>
<p>体素约一像素模式把 160² 线性观测量按 4×4、8×8 或 16×16 分块平均到 40²、20² 或 10²，保留原图每像素采样数的标注。在正视前表面，一个粗体素约投影到 1.07 个像素。只有整个分块都落入原统计区域才计分，详见 pixel-scale.csv。</p>
<p>同一相机和帐篷像素滤波。Lambert 反照率为 (0.65, 0.46, 0.26)，黑色环境，方向光指向光源的方向为归一化的 (−0.45, 0.6, 1)，各通道辐照度为 4。最多 20 次反弹。测试的是指定材质下的几何过滤，不含木材内部的真实吸收、散射和折射。</p>
<p>仅在帐篷滤波范围完整落入单位立方体投影的像素上计算指标。扫描范围映射到世界坐标 [−0.5, 0.5]³。几何透射率 T 是整条主射线未碰到木质壁的概率。T 和线性 RGB 均使用平均绝对误差，RGB 三通道等权。背景光为零，完整光照图中的黑色既可能对应透射，也可能对应阴影。</p>
<p>法线向量误差是各像素两条平均法线之差的长度在区域内的均值。每个样本命中时计单位法线，未命中时计零。首碰距离按命中条件求均值，两图命中率均至少 50% 的像素才比较距离。夹角还要求两图的条件平均法线长度均至少 0.25。不同方法的夹角、距离有效像素数可能不同，详见 metrics.csv。</p>
<p>绝对误差模式保留参考图，右侧三列展示误差，超出色标范围的值按上限显示。有限采样会使逐像素误差偏高，尤其是低命中率区域和多次反弹光照。小幅差异需要独立随机种子复测。</p>
</details></section>
<footer>扫描来源　Tim Koddenberg (2025)　<a href="https://zenodo.org/records/16525101">杨木微 CT 数据</a>　·　<a href="https://doi.org/10.1007/s00107-025-02329-6">A new dimension in wood anatomy education</a></footer>
<script>
const data=__DATA__, el=id=>document.getElementById(id);
const names={ref:'原始扫描',macro:'Macrofacet',single:'单核 Lattice',dual:'双核 Lattice'};
const state={views:'front',lod:'32',modes:'radiance'};
const modes={
 radiance:['完整光照','RGB MAE','rgb_mae',4,'统一曝光，线性 RGB 截至 [0, 1] 后转为 sRGB。'],
 T:['透射率','T 误差','T_mae_pp',2,'白色表示全部透过，黑色表示全部命中。'],
 normal:['首碰法线','向量误差','normal_l2',4,'世界法线由 XYZ 映射到 RGB，未命中计黑色。'],
 depth:['首碰距离','距离 MAE','depth_mae',4,'按命中条件求平均距离，命中率低于 50% 的像素计黑色。']
};
const views={front:'正视',oblique:'斜视 30°'};
const groups={views,lod:Object.fromEntries(data.levels.map(x=>[x,x+'³'])),modes:Object.fromEntries(Object.keys(modes).map(k=>[k,modes[k][0]]))};
for(const [id,labels] of Object.entries(groups)){
 const keys=id==='lod'?data.levels.map(String):Object.keys(labels);
 for(const key of keys){
   const b=document.createElement('button');b.textContent=labels[key];b.dataset.key=key;
   b.onclick=()=>{state[id]=key;draw()};el(id).append(b)
 }
}
el('ramp').style.background='linear-gradient(90deg,'+data.colors.map(c=>'rgb('+c.join(',')+')').join(',')+')';
const fmt=(x,d=4,unit='')=>x==null?'—':x.toFixed(d)+unit;
function draw(){
 const {views:view,lod,modes:m}=state,small=el('pool').checked,imgs=small?data.pooled[view][lod]:data.images[view],mode=modes[m],error=el('error').checked;
 for(const id in groups)for(const b of el(id).children)b.setAttribute('aria-pressed',b.dataset.key===state[id]);
 el('meaning').textContent=error?'左列保留参考图。其余三列显示区域内的逐像素'+mode[1]+'，色标固定。':mode[4];
 el('bar').style.display=error||m==='depth'?'flex':'none';
 el('low').textContent=error?'0':'近 3';el('high').textContent=error?(m==='T'?'50 个百分点':data.scales[m]):'远 5';
 el('cards').innerHTML=['ref',...data.methods.map(t=>t+'-'+lod)].map((tag,i)=>{
   const v=imgs[tag],s=v.stats,title=names[s.method],src=error&&i?v.errors[m]:v.maps[m];
   const label=i?mode[1]+'　<strong>'+fmt(s[mode[2]],mode[3],m==='T'?' 个百分点':'')+'</strong>':'平均透射率　<strong>'+fmt(s.mean_T_pct,2,'%')+'</strong>';
   return '<figure><figcaption>'+title+'<small>'+s.lod+'³ · '+s.spp+' spp</small></figcaption><div class="frame"><img alt="'+title+' '+mode[0]+'" src="'+src+'"></div><div class="value">'+label+'</div></figure>'
 }).join('');
 const r=imgs.ref.stats;
 el('area').textContent='各图 '+r.width+' × '+r.width+' px　·　立方体投影内部 '+r.pixels.toLocaleString()+' 个像素参与主要指标。';
 el('heading').textContent=views[view]+(small?'　·　线性分块平均，spp 按原图标注':'　·　各分辨率对照');
 el('stats').innerHTML=Object.values(imgs).map(({stats:s})=>{
   const ref=s.method==='ref';
   const vals=[['T_mae_pp',2],['normal_l2',4],['angle_deg',1,'°'],['depth_mae',4],['rgb_mae',4]];
   return '<tr class="'+(String(s.lod)===lod?'current':'')+'"><td>'+names[s.method]+'</td><td>'+s.lod+'³</td><td>'+s.spp+'</td><td>'+fmt(s.mean_T_pct,2,'%')+'</td>'+
     vals.map(([key,d,unit])=>'<td class="'+(key===mode[2]?'highlight':'')+'">'+(ref?'—':fmt(s[key],d,unit))+'</td>').join('')+'</tr>'
 }).join('');
}
function zoom(){el('cards').classList.toggle('zoom',el('zoom').checked)}
function focusAt(e){
 const frame=e.target.closest('.frame');if(!frame)return false;
 const a=frame.getBoundingClientRect(),pos=(e.clientX-a.left)/a.width*100+'% '+(e.clientY-a.top)/a.height*100+'%';
 for(const img of el('cards').querySelectorAll('img'))img.style.transformOrigin=pos;
 return true;
}
el('cards').onclick=e=>{if(focusAt(e)){el('zoom').checked=!el('zoom').checked;zoom()}};
el('cards').onpointermove=e=>{if(el('zoom').checked)focusAt(e)};
el('pool').parentElement.hidden=!data.pooled;el('pool').onchange=draw;
el('error').onchange=draw;el('zoom').onchange=zoom;draw();zoom();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", "--input", type=Path, default=DEFAULT)
    report(parser.parse_args().folder)
