"""Build a side-by-side offline comparison of real .gpis fields from CompareFixedDelta.py."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from CompareFixedDelta import CASES, METHODS, OUT
from DenoiseReport import display, png


def name(case):
    if case.startswith("Dragon-s"):
        return "Dragon · σ/" + case.split("-s")[1]
    return "Dragon · 原始" if case == "DragonGPIS" else case


def image(rgb, text):
    return f'<figure><figcaption>{text}</figcaption><img alt="{text}" src="data:image/png;base64,{png(rgb)}"></figure>'


def mse_estimate(delta):
    # Cross-products across paired batches remove the diagonal contribution of MC noise.
    n = len(delta)
    x = delta.reshape(n, -1).astype(np.float64)
    gram = x @ x.T / x.shape[1]
    np.fill_diagonal(gram, 0)
    return float(gram.sum()/(n*(n-1)))


def summarize(root, case):
    folder = root / case
    d, l = meta = [json.loads((folder / f"{k}.json").read_text(encoding="utf8")) for k in METHODS]
    for key in ("name", "asset", "width", "height", "seed", "sun", "sunRGB", "ground", "extent", "batches"):
        if d[key] != l[key]:
            raise ValueError(f"Mismatched {case} {key}")
    if d['settings']['tracking'] != 'fixed' or l['settings']['latticeSpacingInEll'] != .5:
        raise ValueError(f"Unexpected configuration for {case}")
    for k in d["settings"].keys() & l["settings"].keys():
        if d["settings"][k] != l["settings"][k]:
            raise ValueError(f"Mismatched {case} {k}")
    stats = dict(scene=case, width=d["width"], height=d["height"], primary_spp=d["primary"]["spp"],
                 lit_spp=d["lit"]["spp"], frames=len(d['lit']['ms']))
    stages = {}
    for stage in ("primary", "lit"):
        if d[stage]["spp"] != l[stage]["spp"]:
            raise ValueError("Sample counts differ")
        for k, cfg in zip(METHODS, meta):
            ts = cfg[stage]["ms"]
            if len(ts) != stats["frames"] or min(ts) <= 0 or not np.isfinite(ts).all():
                raise ValueError("Bad GPU timings")
            for q in (25, 50, 75):
                stats[f"{stage}_{k}_p{q}_ms"] = float(np.percentile(ts, q))
        stats[stage+"_fixed_div_lattice"] = d[stage]["p50"] / l[stage]["p50"]
        a, b = [np.load(folder / f"{k}-{stage}.npy") for k in METHODS]
        if a.shape != b.shape or a.shape[:3] != (d["batches"], d["height"], d["width"]):
            raise ValueError("Batch shape mismatch")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Nonfinite output")
        if stage == "primary":
            a, b = a[..., 0], b[..., 0]
            for k, x in zip(METHODS, (a,b)):
                if x.min() < 0 or x.max() > 1 or not 0 < x.mean() < 1:
                    raise ValueError("Invalid coverage")
                stats["coverage_"+k] = float(x.mean(dtype=np.float64))
            stats["coverage_gap_pp"] = 100*(stats["coverage_fixed"]-stats["coverage_lattice"])
            stats["coverage_cross_mse"] = mse_estimate(a-b)
            mask = np.maximum(a.mean(axis=0), b.mean(axis=0)) >= .5
            views = [np.repeat(x.mean(axis=0)[...,None], 3, axis=2) for x in (a,b)]
        else:
            stats["object_linear_rgb_cross_mse"] = mse_estimate(a[:,mask,:]-b[:,mask,:])
            views = [display(x.mean(axis=0, dtype=np.float64)) for x in (a,b)]
            stats["object_display_mae"] = float(np.abs(views[0]-views[1])[mask].mean())
            for k, x in zip(METHODS,(a,b)):
                stats["object_Y_"+k] = float(x[:,mask,:].mean(axis=(0,1),dtype=np.float64) @ [.2126,.7152,.0722])
        stages[stage] = views
    lit, coverage = stages["lit"], stages["primary"]
    delta = [np.clip(4*np.abs(u-v), 0, 1) for u,v in (lit,coverage)]
    sep = np.ones((stats['height'], 4, 3))*.95
    png(np.concatenate([lit[0],sep,lit[1]],axis=1),folder/"pair.png")
    png(delta[0],folder/"diff.png")
    png(delta[1],folder/"coverage-diff.png")
    title = name(case)
    card = f'<section id="{case}"><h2>{title}</h2>'
    for mode, views in stages.items():
        card += f'<div class="pair {mode}">'
        for tag, cap, view in zip(METHODS, ("固定上界 Delta", "Lattice GPIS"), views):
            v = stats[f"{mode}_{tag}_p50_ms"]
            card += image(view, f"{cap}　{v:.3f} ms")
        card += '</div>'
    card += '<div class="pair diff">'+image(delta[0],"完整光照 · 显示 RGB 绝对差 ×4")+image(delta[1],"首碰覆盖率 · 绝对差 ×4")+'</div>'
    card += (f'<p>首碰覆盖率　Delta {100*stats["coverage_fixed"]:.3f}%　Lattice {100*stats["coverage_lattice"]:.3f}%'
             f'　差值 {stats["coverage_gap_pp"]:+.3f} 个百分点　·　物体区域显示 RGB 平均绝对差 {stats["object_display_mae"]:.4f}</p></section>')
    return stats, card


def work_table(root, cases, counters):
    if not counters:
        return ""
    work = json.loads(counters.read_text(encoding="utf8"))
    stats = json.loads((OUT/"fields"/"stats.json").read_text(encoding="utf8"))
    html = """<details><summary>Dragon 的法向扰动尺度和空碰撞数</summary>
<p>法向尺度为均值异号体素中 σ/(h‖∇μ‖) 的中位数，h 为体素宽度。候选数来自单独计数的完整路径，包含未命中的相机样本。每项是每个相机样本的均值。一次接受会终止该条射线，路径可以发出多条射线。</p>
<div class="scroll"><table><thead><tr><th>场景</th><th>法向尺度</th><th>spp</th><th>相机候选</th><th>反弹候选</th><th>阴影候选</th><th>全部候选</th><th>空碰撞</th></tr></thead><tbody>"""
    for case in cases:
        if not case.startswith('Dragon'):
            continue
        s = stats if case == 'DragonGPIS' else stats['variants'][case+'.gpis']
        w = work[case]
        html += f'<tr><td>{name(case)}</td><td>{s["normal_stddev_over_h"]["p50"]:.3f} h</td><td>{w["spp"]}</td>'
        html += ''.join(f'<td>{w[k]:.2f}</td>' for k in ('primary','continuation','shadow','candidates','nulls'))
        html += '</tr>'
    return html+'</tbody></table></div></details>'


def make_report(root, cases, counters=None):
    rows, cards = zip(*(summarize(root,c) for c in cases))
    with (root / 'results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t = rows[0]
    for r in rows[1:]:
        for key in ('width','height','frames','primary_spp','lit_spp'):
            if r[key] != t[key]:
                raise ValueError(f"Mismatch in {key}")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实场景 · 固定上界 Delta 与 Lattice GPIS</title><style>
*{box-sizing:border-box}body{margin:0;background:#f2f4f6;color:#1c2b36;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:32px 20px}h1{font-size:clamp(24px,3.3vw,36px);letter-spacing:-.03em;line-height:1.3}
h1,h2,p{margin:0 0 10px}small{font-weight:bold;letter-spacing:.1em;color:#106763}h2{font-size:21px}
p,details{color:#485d6d}section,article{padding:18px 22px;border:1px solid #dae1e6;border-radius:12px;background:white;margin:14px 0;scroll-margin-top:85px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;white-space:nowrap;padding:7px 10px;border-bottom:1px solid #e5e9ec}
th:first-child,td:first-child{text-align:left}thead{color:#485d6d}tr:hover{background:#f6f8f9}.scroll{overflow:auto}a{color:#106763;text-underline-offset:3px}
.d{color:#006960;font-weight:650}.l{color:#9d491b;font-weight:650}nav{position:sticky;top:0;z-index:2;display:flex;gap:5px;background:#f2f4f6eb;padding:10px 0;flex-wrap:wrap}
input{opacity:0;position:absolute}label{padding:6px 16px;border:1px solid #cbd7de;border-radius:8px;cursor:pointer;background:white}input:checked+label{background:#193846;color:white}
input:focus-visible+label{outline:3px solid #65a3dd}.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}figure{margin:0}
figcaption{font-weight:600;margin-bottom:5px}img{width:100%;display:block;background:#ddd}section p{margin-top:12px;font-size:14px}
@supports selector(nav:has(input)){.pair{display:none}nav:has(#lit:checked)~section .lit,nav:has(#primary:checked)~section .primary,nav:has(#diff:checked)~section .diff{display:grid}}
summary{font-weight:bold;cursor:pointer}details{margin-top:12px}details p{margin-top:10px}
@media(max-width:740px){.pair{grid-template-columns:1fr}main{padding:16px 9px}article,section{padding:12px}label{padding:5px 10px}}
</style><main><small>FALCOR　/　D3D12　/　GPIS</small><h1>固定上界 Delta 与 Lattice GPIS</h1>"""
    page += f"""<p>{t['width']} × {t['height']}　·　首碰 {t['primary_spp']} spp　·　完整光照 {t['lit_spp']} spp　·　无降噪</p>
<article><h2>每帧每像素一个样本的 GPU 耗时</h2>
<p>单位 ms，越低越快。两组倍数均为较慢一方的耗时除以较快一方。悬停数值可查看四分位区间。</p>
<div class="scroll"><table><thead><tr><th>场景</th><th>首碰 Delta</th><th>首碰 Lattice</th><th>首碰较快方</th><th>光照 Delta</th><th>光照 Lattice</th><th>光照较快方</th></tr></thead><tbody>"""
    for row in rows:
        case = row["scene"]
        page += f'<tr><td><a href="#{case}">{name(case)}</a></td>'
        for stage in ("primary","lit"):
            for k in METHODS:
                q25,q50,q75 = [row[f"{stage}_{k}_p{q}_ms"] for q in (25,50,75)]
                page += f'<td title="P25–P75　{q25:.3f}–{q75:.3f} ms">{q50:.3f}</td>'
            r = row[stage+"_fixed_div_lattice"]
            color, fast = ("l","Lattice") if r>1 else ("d","Delta")
            page += f'<td class="{color}">{fast} {max(r,1/r):.2f}×</td>'
        page += "</tr>"
    page += f"""</tbody></table></div>
{work_table(root,cases,counters)}
<details><summary>实验条件与图像读法</summary>
<p>Dragon 使用原始 L0 网格。标有除数的变体只缩小振幅 σ，保持均值、相关长度、场景相机和 GGX 材质不变。两边使用相同场景的光照、地面、环境贴图与相机抖动种子。首碰模式关闭太阳和地面，输出首碰反照率及距离。完整光照包含阴影和间接光，最多延续 20 次，从第 3 次反弹开始使用俄罗斯轮盘赌。</p>
<p>两边使用 3σ 八叉树与 1³ 叶节点。纯 Delta 在每个 4³ 砖块使用一个预计算上界，所有射线都在候选点按 χ/M 接受。单层 Lattice 使用 Δ = 0.5ℓmin、3ℓ 核半径和 6σ 节点跳跃，关闭体素内多步预测。两者的沿程相关性和法线采样不同。</p>
<p>每阶段预热 5 帧，记录 {t['frames']} 帧 GPIS 通道耗时的中位数，排除场景加载、预计算、图像累积与读回。每个后端独立启动以控制显存占用。图像使用相同的 x/(1+x) 映射与 1/2.2 幂次。显示 RGB 的误差在任一方法首碰覆盖率至少 50% 的像素上统计。差异图包含采样噪声，尤其是尖锐高光。没有独立真值。</p></details></article>
<nav><input id="lit" name="view" type="radio" checked><label for="lit">完整光照</label><input id="primary" name="view" type="radio"><label for="primary">首碰覆盖率</label><input id="diff" name="view" type="radio"><label for="diff">绝对差 ×4</label></nav>"""
    (root/'report.html').write_text(page+''.join(cards)+'</main></html>',encoding='utf8')
    print(root/'report.html')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--cases', choices=CASES, nargs='+', default=list(CASES))
    p.add_argument('--proposals', type=Path, help='Optional per-camera-sample work counters from the same Dragon fields.')
    args=p.parse_args()
    make_report(args.output,args.cases,args.proposals)
