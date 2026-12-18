"""Package the measured PNGs and linear metrics in one offline comparison page."""
import argparse
import base64
import json
from pathlib import Path

from Generate import FOLDS

ROOT = Path(__file__).resolve().parents[2] / "build" / "JointGrid"


def package(folder, directional, independent, output, flat=None):
    data, pictures = {}, {}
    levels = set()
    angles = [-45, 0, 45, 180]

    def add(key, path):
        pictures[key] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    for source, variant in [(folder, "default"), (directional, "ray"), (independent, "independent"), (flat, "flat")]:
        if source is None:
            continue
        for r in json.loads((source / "metrics.json").read_text(encoding="utf-8")):
            n, angle, mode, engine = (r[k] for k in ("nodes", "angle", "mode", "engine"))
            if variant == "flat":
                if (engine != "flat" or mode != "directional" or angle not in angles or r.get("along")
                        or (n not in levels and n != 800)):
                    continue
                # All three XZ resolutions share one full-size pair of prints.
                name = "full" if n == 800 else "flat"
            else:
                if variant != "default" and (mode != "joint" or engine != "lattice"):
                    continue
                if bool(r.get("directional")) != (variant == "ray"):
                    raise ValueError(f"Wrong spacing data in {source}")
                name = variant if variant != "default" else f"{engine}-{mode}"
                if variant == "default":
                    levels.add(n)
                    key = f"mesh/{angle}"
                    if key not in pictures:
                        add(key, folder / f"mesh-{angle}.png")
            key = f"{n}/{angle}/{name}"
            if key in data:
                raise ValueError(f"Duplicate result for {key}")
            data[key] = r
            add(key, source / f"{engine}-{n}-{angle}-{mode}.png")

    modes = ["lattice-mean", "lattice-joint", "macro-joint"]
    if any(k.endswith("-local") for k in data):
        modes.insert(1, "lattice-local")
    if directional:
        modes.append("ray")
    if independent:
        modes.append("independent")
    if flat:
        modes.extend(("flat", "full"))
    for n in levels:
        for angle in angles:
            for m in modes:
                key = f"{800 if m == 'full' else n}/{angle}/{m}"
                if key not in data:
                    if m in ("flat", "full"):
                        raise ValueError(f"Missing {key}. Check the flat material validation in {flat}.")
                    raise ValueError(f"Missing {key}. Run ValidateJoint.py on all four angles first.")
                if flat and angle in (-45, 45) and data[key].get("mix") is None:
                    raise ValueError(f"Missing print projection for {key}")
    if len({(r["width"], r["spp"]) for r in data.values()}) != 1:
        raise ValueError("Use the same image size and sample count throughout")
    target = folder / "reference.json"
    ref = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    if flat and (any(ref.get(a, {}).get("mix") is None for a in ("-45", "45"))
                 or ref["45"]["mix"] == ref["-45"]["mix"]):
        raise ValueError(f"Need distinct ±45° reference projections in {target}. Run ValidateJoint.py first.")
    if flat and (flat / "lighting.json").is_file():
        rows = json.loads((flat / "lighting.json").read_text(encoding="utf-8"))
        methods = {"flat": "flat", "full": "full", "lattice": "lattice-joint", "macro": "macro-joint"}
        for angle in (-45, 0, 45):
            views = [r for r in rows if r["angle"] == angle]
            if len(views) != len(methods) or {r["label"] for r in views} != set(methods):
                raise ValueError(f"Expected one direct lighting result per method at {angle}°")
            if len({r["ref_avg"] for r in views}) != 1:
                raise ValueError(f"Inconsistent reference radiance at {angle}°")
            add(f"lit/{angle}/mesh", flat / f"lit-mesh-{angle}.png")
            for r in views:
                key = f"lit/{angle}/{methods[r['label']]}"
                data[key] = r
                add(key, flat / f"lit-{r['label']}-{angle}.png")
        if len({r["spp"] for r in data.values()}) != 1:
            raise ValueError("Use the same sample count for the lighting and albedo comparisons")
        modes.append("lit")
    blob = json.dumps(dict(data=data, images=pictures, ref=ref, folds=FOLDS, levels=sorted(levels, reverse=True),
                           angles=angles, modes=modes), separators=(",", ":"), allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__PAYLOAD__", blob), encoding="utf-8")
    print(f"{output}  ({len(pictures)} images)")


HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>褶皱织物 · 三维几何与材质联合网格</title>
<style>
:root{color-scheme:dark;--ink:#eef0f8;--muted:#a0adc1;--line:#30394c;--bg:#0f1420;--accent:#8de1ce;--panel:#171f2e}
*{box-sizing:border-box}body{margin:0 auto;max-width:1540px;padding:24px 34px 32px;color:var(--ink);background:var(--bg);font:14px/1.5 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0}h1{font-size:27px;letter-spacing:1px;font-weight:600}header,.bar,.group,.status,footer,.top{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
.kicker{font:600 11px/1.5 'Segoe UI',sans-serif;letter-spacing:2px;color:var(--accent);margin-bottom:4px}
p,.sub,.status,small,footer{color:var(--muted)}.status{font-size:13px} .status b{color:var(--ink)}
.bar{margin:16px 0;padding:11px 14px;border-radius:9px;background:var(--panel)}
button{font:inherit;cursor:pointer;color:inherit;border:0;background:none;padding:0}
.group button{padding:6px 15px;border-radius:6px;background:#273249}.group button:hover{background:#344259}
.group button[aria-pressed=true]{background:var(--accent);color:#102121;font-weight:600}button:focus-visible{outline:2px solid #fff}
#summary{font-size:15px}strong{color:var(--accent)}.scroll{overflow:auto}.grid{min-width:1040px;display:grid;gap:8px 12px;text-align:center;align-items:center}
.heading{padding:0 0 8px;font-size:15px;font-weight:600}.sub{font-size:12px;font-weight:400}.angle{font-size:19px;text-align:left}.angle small{display:block;font-size:13px}
.shot{overflow:hidden;display:block;background:#05070e;border-radius:6px;outline:1px solid #293044;cursor:zoom-in}
.shot:hover{outline-color:var(--accent)}.shot img{display:block;height:140px;width:100%;object-fit:contain;margin:0 auto}
.caption{display:flex;justify-content:center;align-items:center;gap:14px;background:var(--panel);color:#bac6d9;font:12px/24px 'Segoe UI','Microsoft YaHei',sans-serif}
.best .caption{color:var(--accent);background:#183234}.caption b{font-weight:600}
footer{font-size:13px;padding:12px 1px 0;gap:5px}.results{margin-top:34px;border-top:1px solid var(--line);padding:20px 0}
h2{font-size:18px;font-weight:600;margin-bottom:6px}table{width:100%;text-align:right;border-collapse:collapse;margin:15px 0 18px;white-space:nowrap}
th,td{padding:10px;border-bottom:1px solid var(--line)}th{font-weight:400;color:var(--muted)}th:first-child,td:first-child{text-align:left}tbody tr.sel{background:#182f36}
dialog{max-width:95vw;border:1px solid #4c576f;background:var(--panel);color:inherit;border-radius:14px;padding:16px;box-shadow:0 20px 80px #000a}
dialog::backdrop{background:#060912dd}dialog img{display:block;margin:14px auto 0;width:min(896px,85vw);height:auto;background:#060913}
#close{font-size:25px;padding:0 10px;border-radius:5px;background:#2d3850}
@media(max-width:900px){body{padding:18px 14px}.status{display:none}.bar{gap:12px}.grid{min-width:990px}.shot img{height:115px}.caption{gap:6px}h1{font-size:22px}}
</style>
<header><div><div class="kicker">FALCOR  /  GPIS &nbsp; + &nbsp; LENTICULAR WEAVE</div>
<h1>从左右两侧看，印花还会切换吗？</h1></div><div class="status" id="status"></div></header>
<div class="bar"><div class="group" id="lod">横向节点</div><div id="summary"></div><div class="group" id="toggle"></div></div>
<div class="scroll"><div class="grid" id="grid"></div></div>
<footer><span>图下注明线性 RGB 平均绝对误差，绿色标出本行最低值。点击图片可放大。</span><span id="referenceNote">参考图取自细网格可见区间积分，背面使用已知底色。误差排除轮廓。</span><span id="lightNote" hidden>MAE 和均值按内部区域的线性 RGB 辐亮度计算，显示图裁剪到 [0, 1]。</span></footer>
<section class="results" id="lightResults" hidden>
<h2>固定印花参数，改用垂直方向光</h2>
<p>两种平面分辨率沿用反照率实验中的同一个 β，均未针对光照重新拟合。Lattice 和 Macrofacet 读取同一份 101 × 5 × 64 联合网格。</p>
<p>顶光辐照度为 4，平面上的 Lambert 出射辐亮度为方向反照率乘以 4 / π。细网格参考由可见三角面区间的直接光照数值积分得到，保留各面朝向带来的余弦变化。此处不含间接光照。</p>
</section>
<section class="results" id="flatResults" hidden>
<h2>平面材质能保留多少印花切换？</h2>
<p>平面保存 A、B 两幅印花，按从命中点指向相机的单位方向 ω 混色。B 的权重为 ½[1 + tanh(β ωₓ)]，仅用 ±15°、±30°、±60° 拟合 β。表中 ±45° 的侧视图没有参与拟合。</p>
<div class="scroll"><table id="flatTable"></table></div>
<p>MAE 取两张侧视图的平均误差。B 投影衡量颜色在两幅模板间的位置，D 等于 +45° 与 −45° 的 B 投影之差。D / D<sub>mesh</sub> 越接近 100%，印花切换幅度越接近细网格。超过 100% 表示切换过强。</p>
<p>同分辨率平面使用两幅与网格 XZ 节点数匹配的印花，原始印花每幅为 800 × 500。平面不采样 GPIS，只拟合首碰反照率。它不包含褶皱的几何遮挡，也未拟合可用于重光照的 BSDF。</p>
</section>
<section class="results" id="gridResults">
<h2>不同网格分辨率下的首碰反照率误差</h2><p>侧视取 −45° 和 +45° 的平均值。局部拟合和插值校正共享几何场及回归斜率，校正只重新求解截距并更新残差协方差。</p>
<div class="scroll"><table id="table"></table></div>
<p>平均色直接插值线性 RGB。联合模型在命中点复用两组几何残差和未归一化的梯度，在 logit 空间重建颜色。这里关闭了额外的材质噪声。Macrofacet 读取同一份网格，使用固定上界 Delta Tracking。</p>
<div id="speed"></div>
</section>
<dialog id="zoom"><div class="top"><span id="label"></span><button id="close" aria-label="关闭">×</button></div><img id="large" alt=""></dialog>
<script>
const {data,images,levels,angles,modes,folds,ref}=__PAYLOAD__;
const $=id=>document.getElementById(id), first=Object.values(data)[0];
let n=levels.includes(101)?101:levels[0], tab=modes.includes('flat')?'flat':modes.includes('independent')?'independent':'fit';
const labels={mesh:['细三角网格','参考反照率'],'lattice-mean':['平均色','Lattice · 线性 RGB'],'lattice-local':['局部联合拟合','Lattice · 逐节点回归'],'lattice-joint':['联合拟合 + 插值校正','Lattice · 固定最短格距'],'macro-joint':['联合拟合 + 插值校正','Macrofacet · 固定上界'],ray:['联合拟合 + 插值校正','Lattice · 按射线方向定格距']};
labels.independent=['仅位置 + 插值校正','Lattice · 无几何耦合'];
labels.full=['平坦均值面 + 方向材质','800 × 500 · 原始印花'];
const angleNames=['左侧','正面','右侧','背面'];
function key(N,a,m){return m==='mesh'?'mesh/'+a:[m==='full'?800:N,a,m].join('/')}
function val(N,a,m){return data[key(N,a,m)]}
function side(N,m){return (val(N,-45,m).mae+val(N,45,m).mae)/2}
function fmt(x){return x.toFixed(4)}
function mark(a){return (a>0 && a<180?'+':'')+a+'°'}
function choice(root,text,active,fn){
  const b=document.createElement('button');b.textContent=text;b.setAttribute('aria-pressed',active);b.onclick=fn;root.appendChild(b)
}
function renderFlatTable(){
  const methods=['flat','full','lattice-joint','macro-joint'];
  const reference=ref[45].mix-ref[-45].mix;
  function cells(N,m){
    const D=val(N,45,m).mix-val(N,-45,m).mix;
    return '<td>'+fmt(side(N,m))+'</td><td>'+(100*D/reference).toFixed(1)+'%</td>';
  }
  $('flatTable').innerHTML='<thead><tr><th rowspan="2">横向节点</th>'+
    ['平面 · 同分辨率','平面 · 原始印花','Lattice','Macrofacet'].map(title=>'<th colspan="2" style="text-align:center">'+title+'</th>').join('')+
    '</tr><tr>'+'<th style="text-align:right">MAE</th><th>D / D<sub>mesh</sub></th>'.repeat(methods.length)+'</tr></thead><tbody>'+
    levels.map(N=>'<tr class="'+(N===n?'sel':'')+'"><td>'+N+'</td>'+methods.map(m=>cells(N,m)).join('')+'</tr>').join('')+'</tbody>';
}
function render(){
  const sampling=tab==='ray', independent=tab==='independent', flat=tab==='flat', lit=tab==='lit';
  const level=lit?101:n;
  labels.mesh=['细三角网格',lit?'Lambert 顶光参考':'参考反照率'];
  labels.flat=['平坦均值面 + 方向材质',level+' × '+(Math.ceil((level-1)*5/8)+1)+' · 同 XZ 分辨率'];
  const mean=side(n,independent?'independent':'lattice-mean'),joint=side(n,'lattice-joint');
  $('status').innerHTML='<b>'+first.width+' × '+first.width*5/8+' &nbsp; / &nbsp; '+first.spp+' spp</b> &nbsp; '+(lit?'顶光辐亮度':'首碰反照率')+' &nbsp; / &nbsp; GPIS 3σ 裁剪';
  $('lod').innerHTML=lit?'横向节点 <strong>固定 101</strong>':'横向节点';
  if(!lit)for(const N of levels)choice($('lod'),N,n===N,()=>{n=N;render()});
  $('toggle').replaceChildren();
  if(modes.includes('flat') || modes.includes('ray') || modes.includes('independent')){
    for(const [k,title] of [['fit','材质拟合'],['independent','几何耦合'],['flat','平面方向材质'],['ray','采样格距'],['lit','顶光']]){
      if(k==='fit' || modes.includes(k))choice($('toggle'),title,tab===k,()=>{tab=k;render()});
    }
  }
  const viewKey=(a,m)=>lit?'lit/'+a+'/'+m:key(n,a,m);
  const view=(a,m)=>data[viewKey(a,m)];
  const sideMAE=m=>(view(-45,m).mae+view(45,m).mae)/2;
  const ray=sampling?side(n,'ray'):0;
  $('summary').innerHTML=flat||lit?'侧视 MAE &nbsp; 同分辨率平面 <b>'+fmt(sideMAE('flat'))+'</b> &nbsp; / &nbsp; Lattice <b>'+fmt(sideMAE('lattice-joint'))+'</b>':
    sampling?'侧视误差 &nbsp; 固定格距 '+fmt(joint)+' &nbsp; / &nbsp; 按方向 <strong>'+fmt(ray)+'</strong>':
    '每格 '+(folds/(n-1)).toFixed(1).replace('.0','')+' 道主褶皱 &nbsp; · &nbsp; '+(independent?'加入耦合前后':'侧视误差')+' '+fmt(mean)+' → <strong>'+fmt(joint)+'</strong>';
  const primary=modes.filter(m=>m.startsWith('lattice-') || m==='macro-joint');
  const cols=['mesh',...(flat||lit?['flat','full','lattice-joint','macro-joint']:
    sampling?['lattice-mean','lattice-joint','ray','macro-joint']:
    independent?['lattice-mean','independent','lattice-joint','macro-joint']:primary)];
  const grid=$('grid');grid.style.gridTemplateColumns='72px repeat('+cols.length+', minmax(0,1fr))';
  grid.innerHTML='<div class="sub" style="text-align:left">观察方向</div>'+cols.map(m=>'<div class="heading">'+labels[m][0]+'<div class="sub">'+labels[m][1]+'</div></div>').join('');
  for(const [i,a] of (lit?angles.slice(0,3):angles).entries()){
    const div=document.createElement('div');div.className='angle';div.innerHTML=mark(a)+'<small>'+angleNames[i]+'</small>';grid.appendChild(div);
    const best=Math.min(...cols.slice(1).map(m=>view(a,m).mae));
    for(const m of cols){
      const r=view(a,m),b=document.createElement('button');
      b.className='shot'+(r && r.mae===best?' best':'');
      const mix=r?r.mix:ref[a]?.mix;
      const caption=(r?'<b>MAE '+fmt(r.mae)+'</b>':'参考')+(lit?'<span>均值 '+fmt(r?r.avg:view(a,'flat').ref_avg)+'</span>':
        sampling && r?'<span>'+r.frame_ms.toFixed(1)+' ms</span>':
        (independent || flat) && mix!=null?'<span>B 投影 '+(100*mix).toFixed(1)+'%</span>':'');
      const title=[lit?'顶光':'',mark(a),labels[m].join(' / '),r?((m==='full'||m==='flat')?'':level+' 节点 · ')+'MAE '+r.mae.toFixed(6):''].filter(Boolean).join('　');
      const image=images[viewKey(a,m)];
      b.innerHTML='<img alt="'+title+'"><div class="caption">'+caption+'</div>';b.firstChild.src=image;
      b.onclick=()=>{$('large').src=image;$('large').alt=title;$('label').textContent=title;$('zoom').showModal()};grid.appendChild(b);
    }
  }
  $('referenceNote').hidden=lit;
  $('lightNote').hidden=!lit;
  $('lightResults').hidden=!lit;
  $('flatResults').hidden=!flat;
  $('gridResults').hidden=flat||lit;
  if(lit)return;
  if(flat){renderFlatTable();return}
  $('table').innerHTML='<thead><tr><th>横向节点</th><th>侧视 · 平均色</th>'+(modes.includes('lattice-local')?'<th>侧视 · 局部拟合</th>':'')+
      '<th>侧视 · 联合校正</th><th>侧视 · Macrofacet</th><th>正面 · 平均色</th><th>正面 · 联合校正</th><th>背面 · 联合校正</th></tr></thead><tbody>'+
    levels.map(N=>'<tr class="'+(N===n?'sel':'')+'"><td>'+N+'</td>'+[...primary.map(m=>side(N,m)),val(N,0,'lattice-mean').mae,val(N,0,'lattice-joint').mae,val(N,180,'lattice-joint').mae].map(x=>'<td>'+fmt(x)+'</td>').join('')+'</tr>').join('')+'</tbody>';
  if(independent)$('table').insertAdjacentHTML('beforeend','<caption style="caption-side:bottom;text-align:left;margin-top:12px;color:var(--muted)">仅位置一列使用相同的插值校正，重新拟合不含残差和梯度项的颜色。B 投影是颜色在两种印花模板之间的投影系数，不能直接解释为可见概率。</caption>');
  if(modes.includes('ray'))$('speed').innerHTML='<br><h2>按射线方向调整格距</h2><p>逐帧耗时包含 Testbed 和读回摊销。每项为一次运行的平均值，仅供本机比较。两种设置都对短、长两个分量分别固定格距。</p><div class="scroll"><table><thead><tr><th>观察方向</th><th>固定格距 MAE</th><th>按方向 MAE</th><th>固定格距 ms</th><th>按方向 ms</th></tr></thead><tbody>'+
      angles.map(a=>{const x=val(n,a,'lattice-joint'),y=val(n,a,'ray');return '<tr><td>'+mark(a)+'</td>'+[x.mae,y.mae,x.frame_ms,y.frame_ms].map((x,i)=>'<td>'+x.toFixed(i<2?4:2)+'</td>').join('')+'</tr>'}).join('')+'</tbody></table></div>';
}
$('close').onclick=()=>$('zoom').close();render();
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "comparison")
    p.add_argument("--directional", type=Path)
    p.add_argument("--independent", type=Path, help="Validation of the projected position-only files")
    p.add_argument("--flat", type=Path, help="Flat directional material validation with matched and full-size prints")
    p.add_argument("--output", type=Path, default=ROOT / "comparison.html")
    args = p.parse_args()
    package(args.input, args.directional, args.independent, args.output, args.flat)
