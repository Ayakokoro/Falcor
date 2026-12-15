"""Build the offline 196^3 Bay Cedar component-separation report from saved captures.

Run after TestJointNormal, the first-hit diagnostics and the 2048 spp captures.
Additional model names in test.json are included automatically. Requires NumPy only.
"""
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np

from NormalHistogram import compare
from ReportKernelPair import SINGLE, capture
from ReportMixture import NAMES as PREVIOUS, OUT as MIXTURE
from ReportNormalLimit import VIEWS, plates, read, summarize
from ReportVisibilityFit import png, table
from ValidateJointNormal import CHECK, KEY, REFERENCES, evaluate, gpis, load_control, paired_rgb_se


OUT = MIXTURE.parent / 'separation-196'
ARCHIVED = ('mesh', 'original', 'wide_joint', 'shared', 'full')
LABELS = dict(mesh=PREVIOUS['mesh'], original=PREVIOUS['original'], wide_joint='联合单核',
              shared='共享均值与振幅', full='完整混合', moment='簇二阶矩', axes='指定主轴',
              axes_sum='同主轴 · 加法核', split='主轴与均值梯度', refit='共享组再拟合', calibrated='分离组再拟合')
STAGES = [('moment', 'axes'), ('axes', 'split'), ('split', 'calibrated'), ('refit', 'calibrated'),
          ('axes', 'axes_sum')]
RAY_ERRORS = ('weighted_score', 'lambert_mse', 'centered_mse', 'conditional_mse', 'sun_mse')
MODES = VIEWS + [('法线直方图', '横轴为方位角，纵轴从下到上为法线 Y 分量。所有图共用色标，亮度随概率质量的平方根增加。')]


def label(name):
    return escape(LABELS.get(name, name))


def paired(test, before, after):
    """TestJointNormal stores a comparison under the baseline, in either direction."""
    controls = test['paired']
    if after in controls.get(before, {}):
        values, sign = controls[before][after], 1
    else:
        values, sign = controls[after][before], -1
    delta = {}
    for k in RAY_ERRORS:
        d = sign * values[k]['delta']
        np.testing.assert_allclose(d, test['stats'][after][k] - test['stats'][before][k], atol=1.e-10)
        delta[k] = dict(delta=d, se=values[k]['se'])
    return delta


def collect(work):
    test = read(work/'test.json')
    if not set(ARCHIVED[1:]).issubset(test['stats']):
        raise ValueError('Missing archived baselines in the independent ray test')
    names = ['mesh', *(k for k in LABELS if k in test['stats']), *(k for k in test['stats'] if k not in LABELS)]
    mesh = load_control(REFERENCES, KEY, 'original')
    ref, truth = mesh['features'], mesh['rgb']
    shape = read(CHECK/'lit.json')[KEY]
    if int(mesh['spp']) != 2048 or shape['samples'] != 2048 or ref.shape[:2] != (25, 40):
        raise ValueError('Expected the 40 × 25 detail camera with 2048 spp')
    result = dict(camera=shape, images={}, histograms={}, diagnostics={}, config={}, changes=[], rays=test)
    images, lit, hists = {}, {}, {}
    for name in names:
        if name == 'mesh':
            feat, rgb, stats = ref, truth, {}
        else:
            if name == 'original':
                vis = load_control(REFERENCES, KEY, 'gpis')
                feat, spp = vis['features'], int(vis['spp'])
                batches = gpis(CHECK, KEY, 'fitted', 'lit', shape)
            else:
                source = SINGLE if name == 'wide_joint' else MIXTURE if name in ARCHIVED else work
                feat, batches, spp = capture(source/'validation'/name, shape)
            if spp != shape['samples']:
                raise ValueError(f'Unexpected capture sample count for {name}')
            lit[name] = batches
            rgb = batches.mean(0)
            stats = evaluate(feat, batches, mesh)
        stats.update(summarize(feat, ref))
        result['images'][name] = stats
        images[name] = plates(feat, rgb, ref, truth)
        path = (MIXTURE if name in ARCHIVED else work)/'hist'/f'{name}.npz'
        with np.load(path) as f:
            if int(f['spp']) != shape['samples']:
                raise ValueError(f'Unexpected histogram sample count for {name}')
            np.testing.assert_allclose([float(f['coverage']), float(f['mean_y'])],
                                       [stats['coverage'], stats['mean_normal_y']], atol=1.e-6, rtol=0.)
            hists[name] = f['hist']
        result['histograms'][name] = compare(MIXTURE/'hist/mesh.npz', path)

        # The additive control uses the very same Q1 and Q2 at training hits.
        source = 'axes' if name == 'axes_sum' else name
        path = work/'diagnostics'/f'{source}.json'
        if source in ('shared', 'full', 'moment', 'axes', 'split', 'refit', 'calibrated') or path.exists():
            result['diagnostics'][name] = read(path)
        fit = work/name/'fit.json'
        if name not in ARCHIVED and fit.is_file():
            result['config'][name] = read(fit)['config']

    peak = max(v.max() for v in hists.values())
    for name, hist in hists.items():
        result['histograms'][name].update(marginal_y=hist.sum(1).tolist(), down_fraction=float(hist[:3].sum()))
        count = np.sqrt(hist[::-1, :, None] / peak)
        images[name].append(png(np.array([.028, .13, .15]) + count * [.95, .69, .20]))

    matches = [('shared', k) for k in lit if k != 'shared']
    matches += [(a, b) for a, b in STAGES if a in lit and b in lit]
    for before, after in matches:
        a, b = (result['images'][k] for k in (before, after))
        ha, hb = (result['histograms'][k] for k in (before, after))
        diff = {k: b[k]-a[k] for k in ('coverage_mae', 'conditional_cosine_mae', 'hit_cosine_mae')}
        result['changes'].append(dict(before=before, after=after, **diff, tv=hb['tv']-ha['tv'],
                                      tile_tv=hb['tile_tv']-ha['tile_tv'],
                                      rgb_delta=b['rgb']['mae']-a['rgb']['mae'],
                                      rgb_se=paired_rgb_se(lit[before], lit[after], truth),
                                      rays=paired(test, before, after)))
    return result, images


def diagnostic_table(data):
    def fmt(v, spec='.3f', unit=''):
        return '—' if v is None else format(v, spec) + unit

    rows = []
    for name, x in data['diagnostics'].items():
        if name == 'axes_sum':
            continue
        weight = data['rays']['mixtures'].get(name, {}).get('probability_first')
        rows.append([label(name), fmt(weight), f"{x['hits']:,}", fmt(x['axis_valid']/x['hits'], '.1%'),
                     fmt(x['axis_angle_p50'], '.1f', '°'), fmt(x['axis_gt45_fraction'], '.1%'),
                     fmt(x['best_normal_angle_p50'], '.1f', '°'), fmt(x['relative_frobenius_p50']),
                     fmt(x['mean_gradient_rms']), fmt(x['separation_valid']/x['hits'], '.1%'),
                     fmt(x['separation_p50']), fmt(x['separated_fraction'], '.1%')])
    return table(['模型', 'π', '首碰数', '双轴有效', '轴夹角', '夹角 > 45°', '最近法线角', 'Q 差',
                  '梯度差 RMS', 'D 有效', 'D 中位数', 'D > 0.25'], rows)


def absolute_tables(data):
    camera, rays = [], []
    for name, x in data['images'].items():
        h = data['histograms'][name]
        err = ['—']*4
        if name != 'mesh':
            err = [f'{v:.6f}' for v in (x['coverage_mae'], x['conditional_cosine_mae'],
                                         x['hit_cosine_mae'], x['rgb']['mae'])]
            t = data['rays']['stats'][name]
            rays.append([label(name), *(f'{t[k]:.7f}' for k in RAY_ERRORS), f"{t['low_mass_fraction']:.2%}"])
        camera.append([label(name), f"{x['transmission']:.5f}", f"{x['mean_normal_y']:.5f}",
                       f"{x['sun_given_hit']:.5f}", f"{h['down_fraction']:.2%}",
                       f"{h['tv']:.6f}", f"{h['tile_tv']:.6f}", *err])
    return (table(['模型', '平均 T', '法线 Y', '平均 C', 'Y < −0.5', '全图 TV', '分块 TV',
                   'T MAE', 'C MAE', 'pC MAE', 'RGB MAE'], camera),
            table(['模型', '加权 Brier', 'pC MSE', '去均值 MSE', 'C MSE', '太阳 MSE', '低概率'], rays))


def change_tables(data):
    camera, rays = [], []
    for x in data['changes']:
        pair = label(x['before']) + ' → ' + label(x['after'])
        camera.append([pair, *(f'{x[k]:+.6f}' for k in ('tv', 'tile_tv', 'coverage_mae',
                                                        'conditional_cosine_mae', 'hit_cosine_mae')),
                       f"{x['rgb_delta']:+.6f} ± {x['rgb_se']:.6f}"])
        rays.append([pair, *(f"{x['rays'][k]['delta']:+.7f} ± {x['rays'][k]['se']:.7f}" for k in RAY_ERRORS)])
    return (table(['对照 → 比较', '全图 TV', '分块 TV', 'T MAE', 'C MAE', 'pC MAE', 'RGB MAE ± SE'], camera),
            table(['对照 → 比较', '加权 Brier', 'pC MSE', '去均值 MSE', 'C MSE', '太阳 MSE'], rays))


def viewer(data, images):
    names = list(images)
    options = ''.join(f'<option value="{i}">{label(k)} · {escape(k)}</option>' for i, k in enumerate(names) if i)
    default = names.index('calibrated') if 'calibrated' in names else len(names)-1
    buttons = ''.join(f'<button type="button">{escape(title)}</button>' for title, _ in MODES)
    charts = []
    for k in names:
        h, x = data['histograms'][k], data['images'][k]
        charts.append(dict(curve=h['marginal_y'], views=images[k],
                           errors=None if k == 'mesh' else [h['tv'], x['coverage_mae'],
                                                            x['conditional_cosine_mae'], x['rgb']['mae']]))
    cards = ''.join('<figure><figcaption></figcaption><img><small></small></figure>' for _ in range(3))
    return f"""
<section><h2>同一相机下的图像与法线分布</h2>
<div class="controls"><label>对照 <select id="a">{options}</select></label>
<label>比较 <select id="b">{options}</select></label></div>
<div id="modes">{buttons}</div><p id="note"></p>
<div class="cards">{cards}</div>
<p id="delta"></p>
<h3>首碰法线 Y 分量的边缘分布</h3>
<svg viewBox="0 0 760 233" role="img" aria-label="命中后法线 Y 的分箱比例"></svg>
<p>横轴为分箱中心，纵轴为该区间占全部命中的比例。曲线颜色对应上方三个面板。负值表示法线朝下。</p>
</section>
<script>
const data = {json.dumps(charts)};
const notes = {json.dumps([s for _, s in MODES])};
const a = document.getElementById('a'), b = document.getElementById('b');
a.value = {names.index('shared')};
b.value = {default};
""" + r"""
const buttons = [...document.querySelectorAll('#modes button')];
const cards = [...document.querySelectorAll('figure')];
const colors = ['#19383a','#006da3','#b94b13'];
const topY = Math.ceil(20*Math.max(...data.flatMap(d=>d.curve)))/20;
let mode = 0;
function show() {
  const ids = [0, Number(a.value), Number(b.value)];
  const names = ['三角网格 PT', a.selectedOptions[0].text, b.selectedOptions[0].text];
  buttons.forEach((el,i)=>el.setAttribute('aria-pressed', String(mode===i)));
  document.getElementById('note').textContent = notes[mode];
  const svg = document.querySelector('svg');
  svg.replaceChildren();
  function item(tag, attrs, text='') {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for(const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
    el.textContent = text;
    svg.appendChild(el);
  }
  for(let j=0; j<=4; j++) {
    const y = 195-44*j;
    item('line',{x1:48,x2:750,y1:y,y2:y,stroke:'#d9e3e1'});
    item('text',{x:22,y:y+5},(25*j*topY).toFixed(1)+'%');
  }
  const x = i=>76+58*i;
  for(let i=0; i<12; i++) item('text',{x:x(i),y:218},((i+.5)/6-1).toFixed(2));
  cards.forEach((card,j)=>{
    const d = data[ids[j]], img = card.querySelector('img');
    card.style.color = colors[j];
    card.querySelector('figcaption').textContent = names[j];
    img.src = d.views[mode];
    img.alt = names[j]+' · '+buttons[mode].textContent;
    card.querySelector('small').textContent = d.errors ?
      '全图 TV '+d.errors[0].toFixed(5)+'　RGB MAE '+d.errors[3].toFixed(5) : '网格参考';
    const points = d.curve.map((v,i)=>[x(i),195-176*v/topY].join(',')).join(' ');
    item('polyline',{points,stroke:colors[j],fill:'none','stroke-width':3,'stroke-dasharray':['none','9 4','3 3'][j]});
  });
  const change = ['全图 TV','T MAE','C MAE','RGB MAE'].map((s,i)=>{
    const d = data[ids[2]].errors[i]-data[ids[1]].errors[i];
    return s+' '+(d>0?'+':'')+d.toFixed(6);
  });
  document.getElementById('delta').textContent = '比较组减去对照组　'+change.join('　·　');
}
buttons.forEach((el,i)=>el.onclick=()=>{mode=i;show();});
a.onchange=b.onchange=show;
show();
</script>"""


STYLE = """
body{max-width:1450px;margin:0 auto;padding:3%;color:#173437;background:#f1f5f3;font:16px/1.65 system-ui,sans-serif}
h1,h2,figure{margin:0}h1{font-size:clamp(26px,3vw,38px)}h2{font-size:22px}h3{margin:22px 0 5px}
p{max-width:100ch;color:#365456;margin:10px 0 16px}
header{color:#216355;letter-spacing:.08em;font-weight:650}
section{background:white;border:1px solid #d9e5df;border-radius:14px;padding:22px;margin:20px 0}
.controls{display:flex;gap:18px;flex-wrap:wrap;margin:12px 0}
button,select{color:#124437;background:white;border:1px solid #bfd2cf;padding:5px 9px;border-radius:6px;
font:inherit;margin:3px;cursor:pointer}button[aria-pressed=true]{background:#155748;color:white}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
figure{border-top:3px solid currentColor}figcaption{font-weight:650;margin:6px 0}
img{width:100%;display:block;image-rendering:pixelated;margin-bottom:5px}
svg{display:block;max-width:900px;margin:10px auto;font-size:12px;fill:#445c60;text-anchor:middle}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}
table,small,#delta{font-variant-numeric:tabular-nums}
td,th{padding:8px;text-align:right;border-bottom:1px solid #e0e9e5;background:white}
td:first-child,th:first-child{text-align:left;position:sticky;left:0}
th{background:#ebf4f0}tr:hover td{background:#f5f8e9}#delta{background:#eff7f4;padding:10px;max-width:none}
@media(max-width:700px){.cards{grid-template-columns:1fr}section{padding:12px}.controls{gap:4px}}
"""


def document(data, images):
    camera, rays = absolute_tables(data)
    dc, dr = change_tables(data)
    t = data['rays']
    thresholds = {d['axis_gap_threshold'] for d in data['diagnostics'].values()}
    if len(thresholds) != 1:
        raise ValueError('Training-hit diagnostics use different axis thresholds')
    config = data['config'].get('axes', {})
    selection = ''
    if {'observed', 'nodes', 'rotated', 'angle_min'} <= config.keys():
        selection = (f"树冠共 {config['nodes']:,} 个可训练节点，其中 {config['observed']:,} 个同时观测到两簇。"
                     f"指定主轴时将其中 {config['rotated']:,} 对夹角不足 {config['angle_min']:g}° 的轴对称旋开。"
                     "这个下限约束节点，三线性插值后的夹角可以更小。")
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · GP 分量分离实验</title><style>{STYLE}</style></head><body>
<header>isBayCedar　·　196³　·　40 × 25　·　2048 spp　·　目标深度每体素 {data['camera']['voxel_in_pixels']:.2f} 像素</header>
<h1>分开两个 GP 分量后，首碰法线和外观怎样变化？</h1>
<p>从共享均值与振幅的混合模型出发，独立改变方向核、均值差和透射率拟合。每条相机路径以概率 π 选第一分量，阴影与反弹沿用该选择。比较同时检查训练首碰位置的参数、近景图像和独立射线。结果只涵盖这棵树、当前分辨率和采样设置。</p>
{viewer(data, images)}
<section><h2>训练首碰位置的分离程度</h2>
<p>簇二阶矩组用两簇法线各自的 E[nnᵀ] 近似梯度二阶矩，按 σ² 换算为精度矩阵 Q 并限制特征值。指定主轴组沿两簇方向分别施加允许的最大各向异性。两组都只改两簇均有观测的节点。{selection}</p>
<p>主轴与均值梯度组沿用指定主轴，用相反的均值偏移拟合两分量的梯度差。分离组和共享组分别在相同约束下重新拟合透射率，只优化两分量共用的均值偏移，方向核、振幅和两均值之差保持固定。比较两组再拟合结果，可以控制额外透射率训练的影响。</p>
<p>加法核与指定主轴组共用同一套参数，渲染时两份独立噪声各占一半方差并相加，因此共用一行参数诊断。完整混合组来自此前独立拟合的均值、振幅、方向核和全局权重。</p>
{diagnostic_table(data)}
<p>在训练网格的真实首碰位置等权统计。先三线性插值 Q，取最大特征值对应的轴，即相关长度最短的方向。两个 Q 的最大与次大特征值之差都达到各自最大值的 {thresholds.pop():.0%} 时，才计算无向夹角。轴夹角取中位数，最近法线角取每次首碰时两轴与网格法线夹角的较小值，再取中位数。不同组的有效点集可能不同。这些角度衡量参数方向，采样法线另在图像和独立射线上评估。</p>
<p>Q 差为 2‖Q₁−Q₂‖<sub>F</sub> / (‖Q₁‖<sub>F</sub> + ‖Q₂‖<sub>F</sub>) 的中位数。梯度差 RMS 为世界坐标下 ‖∇μ₁−∇μ₂‖ 的均方根。D = 2|μ₁−μ₂| / (σ₁+σ₂) 只在分母为正时统计。夹角和 D 的阈值占比分别以各自有效点数为分母。</p></section>
<section><h2>相机图像误差</h2>
<p>T = 1−p，其中 p 是首碰概率。C 为命中后法线与太阳方向正余弦的条件均值，pC 表示未计阴影的首碰受光。C 的逐像素绝对误差按两组较小命中率加权，RGB 来自完整光照的线性图像。误差均以网格为参考。</p>
{camera}
<p>将首碰法线按 Y 分量和方位角分成 12 × 24 个等立体角区间。TV 是两个归一化直方图各区间绝对差之和的一半。分块 TV 在每个 8 × 5 像素区域内计算，再按该区域的较小命中数加权。</p>
<h3>配对误差变化</h3><p>右组减左组，负值表示误差下降。先与共享组比较，再并列查看两种方向核干预和各阶段变化。RGB 标准误固定网格参考，由八个对应的 GPIS 采样批次逐对留一估计。</p>
{dc}</section>
<section><h2>独立射线测试</h2>
<p>对 {t['valid']:,} 条有效射线计算两个半段与全段透射率的加权 Brier 分数，权重依次为 ¼、¼、½。在 {t['outside']:,} 条外部起点射线上计算 {t['probes']} 个探测方向的 pC 均方误差，另列太阳方向。去均值一列先逐射线减去探测方向的平均响应。</p>
<p>条件 C 只用其中 {t['mesh_hits']:,} 条网格命中射线，先合并命中概率和受光矩再求比值，受有限采样影响。低概率列统计预测命中概率低于 0.02 的比例。射线测试采用有限区间积分，图像使用 Falcor 沿线三次求交。</p>
{rays}
<h3>配对误差变化与标准误</h3><p>同样为右组减左组。± 后的标准误按射线来源节点分组计算，只反映本次测试样本的波动，未计重复训练及其他场景或相机差异。</p>
{dr}</section></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=OUT)
    work = parser.parse_args().work
    result, images = collect(work)
    html = document(result, images)
    (work/'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    (work/'report.html').write_text(html, encoding='utf-8')
    print('model T_MAE TV C_MAE pC_MAE RGB_MAE')
    for k, x in result['images'].items():
        if k != 'mesh':
            print(k, *(f'{v:.7f}' for v in (x['coverage_mae'], result['histograms'][k]['tv'],
                                            x['conditional_cosine_mae'], x['hit_cosine_mae'], x['rgb']['mae'])))
    print(work/'report.html')


if __name__ == '__main__':
    main()
