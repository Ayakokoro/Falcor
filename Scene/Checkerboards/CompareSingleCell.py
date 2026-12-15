"""Report the single-cell CPU bounds, held-out statistics and Slang measurements."""
import json
from pathlib import Path

from CompareMacrofacet import table


WORK = Path(__file__).resolve().parents[2]/"build/Checkerboards/single-cell"
LABELS = {
    "B_balanced": "B · 保持边际",
    "C_balanced": "C · 保持边际",
    "C_balanced_jitter": "C · 保持边际，随机格点偏移",
    "C_events": "C · 只优化四状态",
    "local-0.35": "两窄层 · 仅局部噪声",
    "ramp-0.35": "两窄层 · 混合角线性变化",
    "same-0.35": "两窄层 · 两层均为 +1.32",
    "opposite-0.35": "两窄层 · +1.32 和 −1.32",
    "pure_same-0.35": "秩一对照 · 同号",
    "pure_opposite-0.35": "秩一对照 · 异号",
    "uncut": "固定格点，未加分段",
    "uncut_jitter": "随机格点偏移，未加分段",
    "opposite_fixed": "固定格点，加入分段",
}


def load(name):
    return json.loads((WORK/(name+".json")).read_text(encoding="utf8"))


def histogram(rows):
    # The first bin includes paths that start occupied. Plot probability per
    # bin on a square-root scale to keep diffuse interior events visible.
    panels = []
    keys = ["C_balanced","C_events","ramp-0.35","opposite-0.35","pure_opposite-0.35"]
    for i, key in enumerate(keys):
        v = rows[key]["lattice"]
        paths = []
        for j, mass in enumerate(v["first_hit_bins"]):
            h = 67*mass**.5
            if mass:
                paths.append(f'<rect x="{238+j*3}" y="{68-h:.2f}" width="3" height="{h:.2f}"/>')
        panels.append(f"""<g transform="translate(0 {40+80*i})">
        <text x="8" y="35">{LABELS[key]}</text>
        <rect x="238" y="0" width="600" height="68" fill="#eff4f6"/>
        <path d="M433 0v68 M643 0v68" stroke="#abe6d3" stroke-width="30"/>
        <path d="M538 0v68" stroke="#476572" stroke-dasharray="3 3"/>
        <g fill="#164761">{''.join(paths)}</g>
        <text x="883" y="35" text-anchor="middle">{v['T12']:.1%}</text>
        <text x="981" y="35" text-anchor="middle">{v['localized']:.1%}</text></g>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1038 450" role="img">
    <title>同一体素内首次遮挡位置的实测分布</title>
    <rect width="100%" height="100%" fill="white"/>
    <g font-family="Microsoft YaHei,sans-serif" fill="#173f51" font-size="14">
    <text x="8" y="23">首次遮挡位置 · GPU</text>
    <g text-anchor="middle"><text x="238" y="23">0</text>
    <text x="433" y="23">0.325</text><text x="538" y="23">0.5</text>
    <text x="643" y="23">0.675</text><text x="838" y="23">1</text>
    <text x="883" y="23">穿透</text><text x="981" y="23">正确互斥</text></g>
    {''.join(panels)}</g></svg>"""


def comparison(rows, keys):
    body = []
    for key in keys:
        lat, macro = rows[key]["lattice"], rows[key]["macro"]
        body.append([LABELS[key], *[f"{lat[k]:.4f}" for k in ("T1","T2","T12")],
                     f"{lat['cov']:+.4f}", f"{lat['cov_se']:.5f}",f"{lat['localized']:.2%}",
                     f"{macro['T12']:.4f}"])
    return table(("场和约束","T₁","T₂","T₁₂","协方差","标准误","正确互斥","Macrofacet T₁₂"),body)


def main():
    data, bounds, fit, clean = map(load, ("gpu","bounds","fit","fit-clean"))
    rows = data["cases"]
    assert data["ell"] == bounds["ell"] == fit["ell"]
    for key, row in fit["cases"].items():
        assert abs(rows[key]["lattice"]["T12"]-row["lattice"]["T12"])<.006
    (WORK/"first-hit.svg").write_text(histogram(rows),encoding="utf8")
    dtable = []
    for d in (.0875,.175,.35,.6,.8):
        cases = [rows[f"{name}-{d:g}"] for name in ("local","ramp","same","opposite")]
        dtable.append([d,*[f"{row['lattice']['cov']:+.4f}" for row in cases],
                       f"{cases[-1]['macro']['cov']:.4f}"])
    controls = ["local-0.35","ramp-0.35","same-0.35","opposite-0.35",
                "pure_same-0.35","pure_opposite-0.35"]
    models = ["B_balanced","C_balanced","C_balanced_jitter","C_events"]
    cap = bounds["bounds"][0]
    macro = rows["C_balanced"]["macro"]
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>单体素内的双层可见性</title><style>
body{{max-width:1120px;margin:auto;padding:3vw;background:#f3f7f8;color:#123747;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}}
h1,h2{{line-height:1.3}}h2{{font-size:21px;margin-top:2em}}a{{color:#007566}}
small,nav{{font-size:14px;color:#486475}}nav a{{margin-right:18px}}
section{{background:#e1f4ee;padding:16px 22px;border-left:4px solid #168369}}
.scroll{{overflow:auto}}table{{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;
white-space:nowrap;font-size:14px;background:white}}th,td{{padding:9px 11px;border-bottom:1px solid #dce8ee;text-align:right}}
th{{font-weight:500;background:#123747;color:white}}td:first-child,th:first-child{{text-align:left}}
img{{display:block;width:100%;margin:1em 0 .5em}}tr:hover{{background:#e1f4ee}}
</style><main><small>Falcor · Checkerboards / 一维射线实验</small>
<h1>单个体素能否保留互补遮挡</h1>
<section>单一连续 GP 可以精确构造互补遮挡。对当前三线性场，固定轴向射线的两个半段各透过一半时，归一化格点模型的协方差下界为正。给定两层位置并在层间改变共享项的符号，三次求交能测出负相关。</section>
<p>将体素宽度设为 1，在 0.325 与 0.675 放置两层。固定射线，不混合像素内的子射线。在同一次随机几何中，前后两个闭半段上的场值处处大于零各记为透过。即使前段被挡，仍单独检测后段。目标为 T₁ = T₂ = 0.5，T₁₂ = 0，协方差 T₁₂ − T₁T₂ = −0.25。</p>
<nav><a href="gpu.json">GPU 数据</a><a href="fit.json">拟合参数</a><a href="fit-clean.json">边界复测</a>
<a href="bounds.json">数值界</a><a href="../../../Scene/Checkerboards/BoundSingleCell.md">下界推导</a></nav>
<h2>首次遮挡是否落在目标层</h2>
<img src="first-hit.svg" alt="同格两层首次遮挡位置，绿色区域是目标位置">
<small>绿带表示各层中心左右 0.025 的范围。柱高为每个宽 0.005 区间概率的平方根，左端包含入射时已处于实体内的样本。正确互斥指入口、中点、出口都在空气中，恰有一段被挡且首次遮挡落在对应绿带内。分母为全部样本。</small>
<h2>1　当前单格参数的拟合结果</h2>
<p>沿轴线，均值 μ、振幅 σ 和混合角 φ 均为线性函数。B 使用局部格点噪声 G，C 使用 cos φ · G + sin φ · Z，Z 为全程共享的独立标准高斯变量。保持边际组以平方惩罚约束两个透射率，尽量减小协方差。四状态组拟合两段透过与遮挡的四种组合。每组 {fit['starts']} 个初值。拟合目标没有直接约束首碰位置，绿带用作独立检查。</p>
{comparison(rows,models)}
<p>只优化四状态时，入口占据率为 {rows['C_events']['lattice']['blocked'][0]:.1%}。另用独立样本在 513 个位置复测，互斥遮挡中仅 {clean['cases']['C_events']['clean_fraction_among_exclusive']:.2%} 的入口、中点和出口都在空气中。</p>
<p>在 σ &gt; 0、|φ| ≤ 1.32、ℓ = 0.32、Δ = 0.16 下，μ/σ 沿轴单调。一侧半段的透射率受中点空气概率与下穿次数限制。当两段边际均为 0.5，中点空气概率小于 {cap['midpoint_air_upper']:.4f}，故 T₁₂ &gt; {cap['T12_lower']:.4f}。这个界适用于归一化格点卷积及包含中点的全正采样。GPU 三次插值单独实测。斜射线、跨格、反弹和像素平均不在该证明范围内。</p>
<h2>2　给定两层位置后，改变同一 GP 的共享项</h2>
<p>以下是手工构造的单格内部剖面。每层用一个紧支撑三次函数 bᵢ，在中心取 1，向左右平滑降至 0。使用 μ = 1 − b₁ − b₂，σ = 0.1(b₁ + b₂)。前两行只改变线性角度，后四行让角度在层内保持常量，在空气中平滑过渡。使用随机格点偏移。</p>
{comparison(rows,controls)}
<p>秩一异号对照取 φ = ±π/2，超出训练的角度上限，此时 F = 1 − b₁ − b₂ + 0.1(b₁ − b₂)Z。两层透过分别要求 Z &gt; 0 和 Z &lt; 0。把减号换成加号后两层同时透过或同时遮挡。由于支撑互不相交，两种场的局部统计完全相同。</p>
<h2>3　改变层间距后的可见性协方差</h2>
{table(("层间距 / h","仅局部噪声","线性混合角","同号 1.32","异号 1.32","Macrofacet 异号"),dtable)}
<p>此表所有行都已提供窄层的位置。线性混合角从左端 +1.32 变化到右端 −1.32。在间距 0.35 时，实际层中心只能取 ±0.462。位置拉开后，层中心的相位差增大，局部噪声的相关性减小。</p>
<h2>4　同一剖面，是否在层边界和中心分段</h2>
{comparison(rows,["uncut","opposite_fixed","uncut_jitter","opposite-0.35"])}
<p>固定偏移使一个格点位于 0.5。宽 0.05 的窄层远窄于格距 0.16，常规格点可能漏掉窄层，也可能在陡峭处产生三次插值过冲。增加六个剖面断点沿用同一组高斯系数，每段仍为三次，增加的是端点求值和求根工作量。</p>
<h2>测量范围</h2>
<p>每行用 {data['paths']:,} 次 Falcor GPU 随机实现，调用项目的格点采样、三次 Hermite 下穿求交与 Macrofacet 方向消光函数。协方差标准误按 16 批估计。这里测量固定射线的几何可见性，未做整图光照渲染。</p>
<p>Macrofacet 在同一参数场上用 {data['macro_steps']:,} 个中点积分方向消光，未另行拟合。固定射线上它满足 T₁₂ = T₁T₂。局部积分不额外处理段首已经在实体内的概率。例如 C 保持边际组在 Macrofacet 下的两个边际为 {macro['T1']:.4f} 和 {macro['T2']:.4f}，与全正测试的边际不同。因此比较跨层相关性的首选是入口、中点、出口均为空气的第 2 组。</p>
</main></html>"""
    (WORK/"report.html").write_text(html,encoding="utf8")
    print(WORK/"report.html")


if __name__ == "__main__":
    main()
