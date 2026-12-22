"""Combine ValidateGeneric.py renders and optional true-hit material diagnostics."""

import argparse
import base64
import csv
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "build" / "LenticularWeave" / "GenericProbe"

# Match the actual voxel width, since the generic cube has 8% padding on each side.
LEVELS = {233: (201, 0.01), 117: (101, 0.02), 59: (51, 0.04)}
# The independent material control uses the same SDF as the main generic bake.
SOURCES = {
    "weak": [
        ("independent", "independent-images", 465),
        ("joint", "base-images", 465),
        ("alternate", "weak257-images", 257),
        ("aware", "paired-aware-images", None),
    ],
    "strong": [
        ("independent", "strong-independent-images", 257),
        ("joint", "strong257-images", 257),
        ("aware", "strong-aware-images", None),
    ],
}
ANGLES = (-45, 45, 0, 180)


def difference(low, high):
    return high - low if low is not None and high is not None else None


def summarize(ref, views):
    """Compare the two oblique views at equal weight. Never impute a missing side."""

    def pair(metric):
        lo, hi = (views.get(angle, {}).get(metric) for angle in (-45, 45))
        return (lo + hi) / 2 if lo is not None and hi is not None else None

    p = [views.get(angle, {}).get("mix") for angle in (-45, 45)]
    target = [ref.get(angle, {}).get("mix") for angle in (-45, 45)]
    d, d_ref = difference(*p), difference(*target)
    return dict(
        p_minus45=p[0],
        p_plus45=p[1],
        reference_minus45=target[0],
        reference_plus45=target[1],
        D=d,
        Dref=d_ref,
        retention_pct=100 * d / d_ref if d is not None and d_ref and abs(d_ref) > 1e-12 else None,
        coverage_minus45=views.get(-45, {}).get("coverage"),
        coverage_plus45=views.get(45, {}).get("coverage"),
        coverage=pair("coverage"),
        mae_black=pair("black"),
        mae_white=pair("white"),
        mae_hit=pair("hit"),
    )


def true_hits(root, profile, reference, picture):
    """Read quadrature on true mesh hits. These predictions are shared by both renderers."""
    folder = root / "oracle" / profile
    path = folder / "metrics.json"
    by_level = {}
    if not path.is_file():
        return by_level
    for rec in json.loads(path.read_text(encoding="utf8")):
        level, angle = rec["nodes"], rec["angle"]
        if level not in LEVELS or angle not in (-45, 45):
            continue
        if rec["case"] != profile or not math.isclose(rec["coverage"], 1.0, abs_tol=1e-4):
            raise ValueError(f"Check yarn profile and true surface coverage in {path}")
        target = reference.setdefault(angle, dict(mix=rec["mesh_mix"], pixels=rec["pixels"], image=None))
        if target["pixels"] != rec["pixels"] or not math.isclose(
            target["mix"], rec["mesh_mix"], abs_tol=1e-6
        ):
            raise ValueError(f"True-hit and GPIS references disagree for {profile} at {angle} degrees")
        if not target["image"]:
            target["image"] = picture(folder / f"texture-{angle}.png")
        rows = by_level.setdefault(level, {})
        if angle in rows:
            raise ValueError(f"Duplicate true-hit result for {level} nodes at {angle} degrees in {path}")
        rows[angle] = dict(
            image=picture(folder / f"oracle-{level}-{angle}.png"),
            mix=rec["mix"],
            coverage=1.0,
            hit=rec["mae"],
            black=rec["mae"],
            white=rec["mae"],
        )
    return by_level


def load_images(root):
    pictures, groups, rows = {}, [], []

    def picture(path):
        if not path.is_file():
            return None
        key = path.relative_to(root).as_posix()
        if key not in pictures:
            pictures[key] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        return key

    for profile, sources in SOURCES.items():
        # References are local to each yarn profile. A partial run may contain
        # only a subset of directions and need not include a mesh image for each.
        reference, available = {}, []
        for method, source, fine in sources:
            folder = root / source
            file = folder / "reference.json"
            if not file.exists():
                if folder.exists() and any(folder.glob("*-*.json")):
                    raise FileNotFoundError(f"Missing mesh reference for {source}")
                continue
            for key, rec in json.loads(file.read_text(encoding="utf8")).items():
                angle = int(key)
                if angle not in ANGLES:
                    continue
                mix = rec["mix"] if angle != 180 else None
                if angle in reference:
                    other = reference[angle]
                    if other["pixels"] != rec["pixels"] or (
                        other["mix"] != mix
                        and (None in (other["mix"], mix) or not math.isclose(other["mix"], mix, abs_tol=1e-6))
                    ):
                        raise ValueError(
                            f"Inconsistent {profile} mesh reference at {angle} degrees in {file}"
                        )
                    if other["image"]:
                        continue
                reference[angle] = dict(
                    mix=mix, pixels=rec["pixels"], image=picture(folder / f"mesh-{angle}.png")
                )
            available.append((method, source, fine))

        # Store each deterministic control only once in the CSV. It has no seed or spp.
        controls = {}
        for level, views in true_hits(root, profile, reference, picture).items():
            row = dict(
                profile=profile,
                engine="mesh",
                h=LEVELS[level][1],
                method="oracle",
                source=f"oracle/{profile}",
                nodes=level,
                fine_nodes=465 if profile == "weak" else 257,
                spp=None,
                seed=None,
                **summarize(reference, views),
            )
            controls[level] = dict(**row, views=views)
            rows.append(row)

        for engine in ("lattice", "macro"):
            for level, (aware, h) in LEVELS.items():
                results = []
                for method, source, fine in available:
                    nodes = aware if method == "aware" else level
                    views = {}
                    for angle in ANGLES:
                        stem = root / source / f"{engine}-{nodes}-{angle}"
                        path = stem.with_suffix(".json")
                        if not path.exists():
                            continue
                        view = json.loads(path.read_text(encoding="utf8"))
                        if (view["engine"], view["nodes"], view["angle"]) != (engine, nodes, angle):
                            raise ValueError(f"Image name and metadata disagree in {path}")
                        if angle not in reference or view["pixels"] != reference[angle]["pixels"]:
                            raise ValueError(f"Check the reference and measurement regions in {path}")
                        if view["coverage"] <= 0:
                            view["hit"] = view["mix"] = None
                        if angle == 180:
                            view["mix"] = None
                        view["image"] = picture(stem.with_suffix(".png"))
                        views[angle] = view
                    if not views:
                        continue
                    settings = {(v["spp"], v["seed"]) for v in views.values()}
                    if len(settings) != 1:
                        raise ValueError(
                            f"Mixed sample settings across angles for {source}, {engine}, {nodes}"
                        )
                    spp, seed = settings.pop()
                    row = dict(
                        profile=profile,
                        engine=engine,
                        h=h,
                        method=method,
                        source=source,
                        nodes=nodes,
                        fine_nodes=fine,
                        spp=spp,
                        seed=seed,
                        **summarize(reference, views),
                    )
                    for angle in (0, 180):
                        for metric in ("coverage", "black", "white", "hit"):
                            row[f"{metric}_{angle}"] = views.get(angle, {}).get(metric)
                    rows.append(row)
                    results.append(dict(**row, views=views))
                if results:
                    if level in controls:
                        insert = sum(r["method"] in ("independent", "joint") for r in results)
                        results.insert(insert, controls[level])
                    angles = [angle for angle in ANGLES if any(angle in r["views"] for r in results)]
                    groups.append(
                        dict(
                            profile=profile,
                            engine=engine,
                            level=level,
                            aware=aware,
                            h=h,
                            results=results,
                            ref=reference,
                            angles=angles,
                        )
                    )
    if not groups:
        raise ValueError(f"No ValidateGeneric.py measurements in {root}")
    return dict(pictures=pictures, groups=groups), rows


def package(root, dest):
    payload, rows = load_images(root)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
    writer.writeheader()
    writer.writerows(rows)
    table = stream.getvalue().encode("utf8")
    payload["csv"] = base64.b64encode(table).decode("ascii")
    blob = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "comparison.html").write_text(HTML.replace("__DATA__", blob), encoding="utf8")
    (dest / "summary.csv").write_bytes(table)
    print(f"Packaged {len(rows)} measurements and {len(payload['pictures'])} images in {dest}")


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>褶皱织物 · 通用几何与材质烘焙</title>
<style>
:root{--ink:#172c37;--muted:#506778;--line:#dfe7e9;--accent:#006c5c;--pale:#e4f5ee;--warn:#974319}
*{box-sizing:border-box}body{margin:0;background:#f4f6f6;color:var(--ink);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1450px;padding:22px 32px 30px;margin:auto}h1,h2,p{margin:0}h1{font-size:26px;line-height:1.5}
h2{font-size:17px;font-weight:650}p,small,.meta,footer{color:var(--muted)}small,.meta,footer{font-size:13px}
h1+p{margin-top:4px}.eyebrow{font-size:11px;letter-spacing:2px;font-weight:700;color:var(--accent)}
header,.controls,.head,footer,.choice{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
a{color:var(--accent);text-underline-offset:4px}button,select{color:inherit;font:inherit;cursor:pointer}
button{border:0;padding:0;background:transparent}button:focus-visible,select:focus-visible{outline:3px solid #2084c8;outline-offset:2px}
.controls,section,details{background:white;border-radius:10px;border:1px solid var(--line);margin-top:14px;padding:14px 18px}
.controls{padding-block:11px}.choice{justify-content:flex-start;gap:6px}.choice span{margin-right:6px;color:var(--muted)}
.choice button{border-radius:6px;padding:6px 12px;background:#eff3f4;font-weight:500}
.choice button[aria-pressed=true]{background:#135849;color:white}.choice button:disabled{opacity:.4;cursor:default}
#context{font-size:13px}.scroll{overflow:auto}
#images{display:grid;gap:9px 10px;align-items:center;text-align:center;margin-top:13px;grid-template-columns:58px repeat(var(--cols),minmax(188px,1fr))}
.title{font-weight:650;font-size:15px}.title small{font-weight:400;display:block;font-size:12px}
.angle{font-weight:600;text-align:left;font-size:17px}.angle small{font-weight:400;display:block}
.shot{border-radius:6px;display:block;overflow:hidden;width:100%;background:#030507;cursor:zoom-in}
.shot img{display:block;object-fit:contain;width:100%;height:140px}.caption{display:flex;justify-content:center;gap:12px;padding:4px 0;font-size:12px;white-space:nowrap;background:#eef2f4;color:#344f61}
.joint .caption{background:var(--pale);color:var(--accent)}.joint,.em{color:var(--accent)}
.oracle .caption,tr.oracle{background:#edf1fd}.oracle .caption,.oracle{color:#374f90}
.missing{display:grid;place-items:center;min-height:130px;background:#f1f4f6;color:var(--muted);border-radius:5px}
#toggle{font-size:13px;color:var(--accent);font-weight:600}#toggle[hidden]{display:none}
table{border-collapse:collapse;margin-top:8px;width:100%;white-space:nowrap;text-align:right}
td,th{padding:6px 10px;border-bottom:1px solid var(--line)}th{font-size:12.5px;color:var(--muted);font-weight:500}
td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:none}tr.joint{background:var(--pale);font-weight:600}
td.warn,.warn{color:var(--warn);font-weight:600}td strong{font-weight:650}
#summary{margin-top:9px;padding:9px 13px;background:#f3f7f8;border-radius:7px;font-size:13px}
#detail{font-size:13px;margin-top:10px}summary{font-weight:600;cursor:pointer}details p{margin-top:8px}
footer{margin-top:13px}dialog{border:none;max-width:95vw;background:#fff;padding:14px 18px;border-radius:10px;color:var(--ink)}
dialog::backdrop{background:#0d1e2cc7}dialog img{display:block;width:min(896px,84vw);height:auto;background:#000;margin-top:11px}
#close{font-size:26px;line-height:1;padding:3px 8px}.notice{font-size:13px;margin-top:8px}
@media(max-width:960px){main{padding:14px}h1{font-size:23px}.controls,section,details{padding:12px}
#images{grid-template-columns:53px repeat(var(--cols),minmax(190px,1fr))}.shot img{height:120px}.choice button{padding:5px 9px}}
</style></head>
<body><main>
<header><div><div class="eyebrow">FALCOR &nbsp; / &nbsp; LATTICE GPIS &nbsp; / &nbsp; LENTICULAR WEAVE</div>
<h1>只给网格和贴图，能保留左右印花的切换吗？</h1>
<p>通用烘焙从原始网格和反照率贴图提取样本。专用对照还知道主褶皱接缝和厚板均值。</p></div>
<a id="csv" download="summary.csv">下载全部指标 CSV</a></header>
<nav class="controls" aria-label="选择场景和渲染参数">
<div class="choice" id="profile"></div><div class="choice" id="engine"></div><div class="choice" id="level"></div>
</nav>
<section>
<div class="head"><h2>左右侧视下的首碰反照率</h2><span class="meta" id="context"></span><button id="toggle"></button></div>
<div class="scroll"><div id="images"></div></div>
<p id="detail"></p></section>
<section>
<div class="head"><h2>印花切换与几何覆盖</h2><span class="meta" id="reference"></span></div>
<div class="scroll"><table>
<thead><tr><th>烘焙方法</th><th>B 投影 −45°</th><th>B 投影 +45°</th><th>切换保留率</th>
<th>覆盖 −45°</th><th>覆盖 +45°</th><th>黑底 MAE</th><th>白底 MAE</th><th>命中 MAE</th></tr></thead>
<tbody id="scores"></tbody></table></div><p id="summary" aria-live="polite"></p>
<p class="notice">保留率越接近 100%，两侧的切换幅度越接近网格。覆盖率低时，即使幸存样本的方向性很强，也可能缺失大块几何。误差越小越好。</p>
</section>
<details><summary>怎样读图与复核指标</summary>
<p>网格参考图按细三角形可见区间积分，背面使用网格底色。两种起伏各用自己的参考。所有图像展示黑底首碰反照率，定量指标使用固定内区的线性 RGB，排除轮廓附近的像素。</p>
<p>无耦合对照保留通用几何，将几何到颜色的回归系数置零，重新拟合仅随位置变化的截距。通用联合用两尺度 SDF 残差和梯度拟合颜色。所有方法均关闭额外材质噪声。</p>
<p>同一起伏下，通用与专用烘焙读取同一批表面样本。专用版利用已知接缝分解两尺度，使用厚板均值、投影面积和专用相关长度约束，排除侧壁。弱起伏的 257³ 对照仅更换输入距离场，仍使用 465³ 那一组的表面样本。</p>
<p id="oracleNote">真实命中诊断用原始三角形确定首碰位置和法线，结合通用烘焙使用的两层 SDF 构造几何残差及梯度，再由已烘焙的通用材质预测颜色。预测阶段不读取原始颜色。该对照仅评估 ±45°，以可见区间数值积分代替随机射线采样，两种渲染器共享结果。网格内区覆盖为 100%，三种 MAE 相同。</p>
<p>同一档位按实际体素宽度对齐。通用立方包围盒每侧留出原始宽度的 8%，专用网格只覆盖织物附近。两者的节点总数、位置和几何约束不同。细 SDF 节点数描述烘焙输入，横向节点数描述渲染时的输出网格。</p>
<p>设像素的首碰率为 α，未命中计黑时的线性颜色为 C，网格参考为 R。B 投影 p = Σ[(C − αA)·(B − A)] / Σ[α‖B − A‖²]，衡量输出偏向哪一幅印花模板，可能超出 0 到 1。D = p(+45°) − p(−45°)，切换保留率为 D / D<sub>ref</sub>。分母为零、缺少侧视或侧视没有命中时，保留率留空。背面不评估印花方向。</p>
<p>覆盖率为 α 的区域均值。黑底和白底 MAE 分别计算 |C − R| 与 |C + 1 − α − R| 的像素及通道均值。命中 MAE 为 Σ‖C − αR‖₁ / (3Σα)，按命中率加权。表中的三种 MAE 均先分别计算左右视角，再对两侧等权平均。</p>
<p>图中数字来自各组独立保存的原始指标。缺测值以横线表示。Lattice 各尺度使用沿射线的保守格距上界，间距系数 0.5。Macrofacet 使用固定上界 Delta tracking。</p></details>
<footer><span>点击任一图像放大，按 Esc 返回。</span><span id="meta"></span></footer>
</main>
<dialog id="zoom"><div class="head"><b id="zoomTitle"></b><button id="close" aria-label="关闭">×</button></div>
<img id="big" alt="所选反照率图"></dialog>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id);
const profiles={weak:'弱起伏 0.85',strong:'强起伏 2.0'}, engines={lattice:'Lattice',macro:'Macrofacet'};
const labels={mesh:'原始网格',independent:'通用 · 无耦合',joint:'通用 · 联合拟合',alternate:'通用 · 更换细 SDF',aware:'织物专用',oracle:'真实命中 + 通用材质'};
const levels={233:'0.01',117:'0.02',59:'0.04'};
const pct=x=>x==null?'—':(100*x).toFixed(2)+'%', num=x=>x==null?'—':x.toFixed(4);
const unique=xs=>[...new Set(xs)];
const get=(g,key)=>g.results.find(r=>r.method===key);
const title=r=>labels[r.method]+(r.method==='alternate'?' '+r.fine_nodes+'³':'');
const angleText=a=>a===-45?'−45°':a===45?'+45°':a+'°';
const angleName={'-45':'左侧','45':'右侧','0':'正面','180':'背面'};
const button=(text,click)=>{
    const b=document.createElement('button');b.textContent=text;b.onclick=click;return b;
};
$('csv').href='data:text/csv;base64,'+data.csv;
$('close').onclick=()=>$('zoom').close();
$('zoom').onclick=e=>{if(e.target===$('zoom'))$('zoom').close()};
let current=data.groups.find(g=>g.profile==='weak'&&g.engine==='lattice'&&g.level===117&&get(g,'joint'))
    ||data.groups.find(g=>get(g,'joint'))||data.groups[0];
let allViews=false;
$('toggle').onclick=()=>{allViews=!allViews;draw()};
function control(key,name,choices){
    const host=$(key);host.innerHTML='<span>'+name+'</span>';
    const entries=Object.entries(choices);
    if(key==='level')entries.sort((a,b)=>Number(a[1])-Number(b[1]));
    for(const [value,text] of entries){
        const pool=data.groups.filter(g=>String(g[key])===value && (key==='profile'||g.profile===current.profile));
        const b=button(text,()=>{
            current=pool.find(g=>g.engine===current.engine&&g.level===current.level)||
                pool.find(g=>g.engine===current.engine)||pool.find(g=>g.level===current.level)||pool[0];
            draw();
        });
        b.setAttribute('aria-pressed',String(current[key])===value);
        b.disabled=!pool.length;host.append(b);
    }
}
function tile(row,angle){
    const ref=row.method==='mesh',v=row.views[angle],box=document.createElement('div');
    if(!v||!v.image){box.className='missing';box.textContent=row.method==='oracle'&&Math.abs(angle)!==45?'仅诊断左右侧视':'缺少此视角图像';return box}
    const name=labels[row.method]+' · '+angleText(angle),src=data.pictures[v.image];
    const image=new Image();image.src=src;image.alt=name;
    const shot=button('',()=>{
        $('big').src=src;$('zoomTitle').textContent=profiles[current.profile]+'  /  '+engines[current.engine]+'  /  '+name;
        $('zoom').showModal();
    });
    shot.className='shot';shot.append(image);
    const c=document.createElement('div');c.className='caption';
    const primary=angle===180?'背面':('B 投影 '+pct(v.mix));
    c.innerHTML='<span>'+primary+'</span><span>'+(ref?'网格参考':'覆盖 '+pct(v.coverage))+'</span>';
    box.className=row.method;
    box.append(shot,c);return box;
}
function scores(r){
    const ratio=r.retention_pct==null?'—':r.retention_pct.toFixed(1)+'%';
    const coverage=x=>'<td class="'+(x!=null&&x<.99?'warn':'')+'">'+pct(x)+'</td>';
    return '<tr class="'+r.method+'"><td>'+title(r)+'</td><td>'+pct(r.p_minus45)+'</td><td>'+pct(r.p_plus45)
        +'</td><td><strong>'+ratio+'</strong></td>'+coverage(r.coverage_minus45)+coverage(r.coverage_plus45)
        +'<td>'+num(r.mae_black)+'</td><td>'+num(r.mae_white)+'</td><td>'+num(r.mae_hit)+'</td></tr>';
}
function draw(){
    const g=current;
    control('profile','细纱线',profiles);control('engine','渲染器',engines);control('level','体素宽度',levels);
    const settings=unique(g.results.filter(r=>r.method!=='oracle').map(r=>r.spp+' spp · 种子 '+r.seed));
    $('context').textContent='224 × 140　'+settings.join(' / ');
    const onlySides=g.angles.filter(a=>Math.abs(a)===45);
    const angles=allViews||!onlySides.length?g.angles:onlySides;
    $('toggle').hidden=onlySides.length===0||onlySides.length===g.angles.length;
    $('toggle').textContent=allViews?'仅看左右侧视':'展开其余视角';
    const columns=[{method:'mesh',views:g.ref},...g.results];
    const grid=$('images');grid.style.setProperty('--cols',columns.length);
    grid.innerHTML='<div></div>'+columns.map(r=>{
        const info=r.method==='mesh'?'细几何参考':r.method==='oracle'?'诊断 · '+r.fine_nodes+'³ SDF':
            r.nodes+' 个横向节点'+(r.fine_nodes?' · '+r.fine_nodes+'³ SDF':'');
        return '<div class="title '+r.method+'">'+labels[r.method]+'<small>'+info+'</small></div>';
    }).join('');
    for(const a of angles){
        const tag=document.createElement('div');tag.className='angle';
        tag.innerHTML=angleText(a)+'<small>'+angleName[a]+'</small>';grid.append(tag);
        for(const r of columns)grid.append(tile(r,a));
    }
    $('scores').innerHTML=g.results.map(scores).join('');
    const ref=g.results[0];
    $('reference').textContent='网格 B 投影　'+pct(ref.reference_minus45)+' → '+pct(ref.reference_plus45)
        +'　 · 　参考差值 '+num(ref.Dref);
    const joint=get(g,'joint'), independent=get(g,'independent');
    const detail=$('detail'),summary=$('summary');
    detail.textContent='图像按黑底显示。B 投影越大，颜色越接近右侧印花。覆盖率衡量固定区域内有多少射线命中。';
    $('oracleNote').hidden=!get(g,'oracle');
    if(get(g,'oracle'))detail.textContent+=' 蓝色列仅作诊断，使用真实命中位置、法线和残差特征，预测时不读取原始颜色。';
    let lines=[];
    if(joint&&joint.coverage!=null)lines.push('通用联合的左右平均覆盖率为 '+pct(joint.coverage)+'。');
    if(joint&&independent&&joint.mae_black!=null&&independent.mae_black!=null){
        lines.push('在同一套通用几何上，加入材质耦合后，黑底误差从 '+num(independent.mae_black)
            +' 变为 '+num(joint.mae_black)+'。');
    }
    if(joint&&joint.D==null)lines.push('通用联合缺少有效的双侧投影，无法计算切换保留率。');
    if(settings.length>1)lines.push('本页样本数或种子不一致，详见 CSV。');
    summary.textContent=lines.join(' ');summary.hidden=!lines.length;
    $('meta').textContent='横向节点按体素宽度对齐　·　共 '+data.groups.length+' 组视图';
}
draw();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Folder containing ValidateGeneric.py image folders"
    )
    parser.add_argument("--output", type=Path, help="Output folder (defaults to --root)")
    args = parser.parse_args()
    package(args.root, args.output or args.root)
