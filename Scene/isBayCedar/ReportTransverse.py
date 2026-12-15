"""Offline transverse-completion experiment. Reads the paired D3D12 captures and ray test."""
import argparse
import json
from pathlib import Path

import numpy as np

from BakeTransverse import DEFAULT
from CaptureTransverse import MODES
from NormalHistogram import compare
from ReportKernelPair import capture
from ReportMixture import OUT as MIXTURE
from ReportNormalLimit import conditional, plates, read, summarize
from ReportSeparation import MODES as VIEWS, STYLE
from ReportVisibilityFit import png, table
from ValidateJointNormal import CHECK, KEY, REFERENCES, evaluate, load_control, paired_rgb_se


LABEL = dict(mesh='三角网格 PT', baseline='原条件高斯', mean='仅条件均值',
             recenter='零均值 · 原协方差', unit='零均值 · 单位迹',
             keep='保留确定项 · 主轴二阶矩', moment='零均值 · 主轴二阶矩',
             projected='主轴 · 投影加权', flat='主轴 · 簇权重',
             best='诊断 · 最近主轴', oracle_cap='诊断 · 网格法线限幅', oracle='诊断 · 网格法线')
RAY_FIELDS = dict(lambert_mse='pC MSE', sun_mse='太阳 pC MSE',
                  conditional_mse='C MSE', supported_mse='C MSE · p ≥ 0.02')
PANELS = VIEWS + [('替换余弦后的受光偏差', '固定本组 p，替换为网格的 C。若网格没有命中则保留原预测。色标同受光偏差。')]


def check_primary(folder, name, base):
    """Compare all primary rays, retaining a discrepancy count when a digest differs."""
    meta = read(folder/name/'capture.json')
    if (meta['name'] != name or meta['sdfTransverseMode'] != MODES[name]
            or meta['model'] != base['model'] or not meta['signature']):
        raise ValueError(f'Unexpected capture metadata for {name}')
    result = dict(signature=meta['signature'], signatures=meta['signatures'],
                  exact=meta['signature'] == base['signature'], mismatches={})
    if not result['exact']:
        with np.load(folder/'baseline/primary-rays.npz') as p, np.load(folder/name/'primary-rays.npz') as q:
            for key in ('hit', 'depth', 'albedo'):
                x, y = p[key], q[key]
                unequal = x != y
                if key == 'albedo':
                    unequal = unequal.any(axis=-1)
                result['mismatches'][key] = dict(count=int(unequal.sum()),
                                                  max_abs=float(np.max(np.abs(x.astype(float)-y))))
    return result


def fixed_c_bias(feat, ref, expected):
    fixed = np.where(ref[..., 0] > 0, feat[..., 0] * conditional(ref)[..., 4], feat[..., 4])
    bias = (fixed-ref[..., 4])[..., None]
    np.testing.assert_allclose(np.abs(bias).mean(), expected)
    x = np.clip(4*bias, -1., 1.)
    return png(.035+np.maximum(x, 0)*[.96,.44,.04]+np.maximum(-x, 0)*[.02,.65,.94])


def collect(work):
    rays = read(work/'test.json')
    for name in LABEL:
        if name not in ('mesh', 'baseline'):
            for key in RAY_FIELDS:
                delta = rays['stats'][name][key]-rays['stats']['baseline'][key]
                np.testing.assert_allclose(rays['paired'][name][key]['delta'], delta, atol=1.e-9)
    mesh = load_control(REFERENCES, KEY, 'original')
    ref, truth = mesh['features'], mesh['rgb']
    shape = read(CHECK/'lit.json')[KEY]
    if not (int(mesh['spp']) == shape['samples'] == 2048 and ref.shape[:2] == (25, 40)):
        raise ValueError('Expected 40 × 25 at 2048 spp')
    result = dict(camera=shape, axes=read(work/'axes.json'), primary={}, images={}, histograms={},
                  changes={}, rays=rays)
    folder = work/'validation'
    base = read(folder/'baseline/capture.json')
    archived, old_lit, old_spp = capture(MIXTURE/'validation/shared', shape)
    if old_spp != shape['samples']:
        raise ValueError('Archived sample count differs')
    images, hists, lit = {}, {}, {}
    for name in ('mesh', *(k for k in LABEL if k in MODES)):
        if name == 'mesh':
            feat, rgb, stats = ref, truth, {}
        else:
            result['primary'][name] = check_primary(folder, name, base)
            feat, batches, spp = capture(folder/name, shape)
            if spp != shape['samples']:
                raise ValueError(f'Unexpected sample count for {name}')
            lit[name] = batches
            rgb = batches.mean(0)
            stats = evaluate(feat, batches, mesh)
        stats.update(summarize(feat, ref))
        result['images'][name] = stats
        images[name] = plates(feat, rgb, ref, truth)
        path = (MIXTURE if name == 'mesh' else work)/'hist'/f'{name}.npz'
        with np.load(path) as f:
            np.testing.assert_allclose([int(f['spp']), float(f['coverage']), float(f['mean_y'])],
                                       [shape['samples'], stats['coverage'], stats['mean_normal_y']],
                                       atol=1.e-6, rtol=0.)
            hists[name] = f['hist']
        direction = compare(MIXTURE/'hist/mesh.npz', path)
        direction.update(marginal_y=hists[name].sum(1).tolist(), down_fraction=float(hists[name][:3].sum()))
        result['histograms'][name] = direction
        if name == 'baseline':
            with np.load(MIXTURE/'hist/shared.npz') as f:
                result['archive_max_abs'] = dict(features=float(abs(feat-archived).max()),
                                                lit=float(abs(batches-old_lit).max()),
                                                hist=float(abs(hists[name]-f['hist']).max()))
        images[name].append(fixed_c_bias(feat, ref, stats['mesh_c_mae']))
    peak = max(v.max() for v in hists.values())
    for name, hist in hists.items():
        level = np.sqrt(hist[::-1, :, None]/peak)
        images[name].insert(-1, png([.028,.13,.15]+level*[.95,.69,.20]))
        if len(images[name]) != len(PANELS):
            raise ValueError('Unexpected panel count')
        if name in ('mesh', 'baseline'):
            continue
        a, b = result['images']['baseline'], result['images'][name]
        delta = {k: b[k]-a[k] for k in ('coverage_mae', 'conditional_cosine_mae', 'hit_cosine_mae')}
        for key in ('tv', 'tile_tv'):
            delta[key] = result['histograms'][name][key] - result['histograms']['baseline'][key]
        result['changes'][name] = dict(**delta, rgb_delta=b['rgb']['mae']-a['rgb']['mae'],
                                      rgb_se=paired_rgb_se(lit['baseline'], lit[name], truth))
    result['projected_vs_moment'] = dict(
        rgb_delta=result['images']['projected']['rgb']['mae']-result['images']['moment']['rgb']['mae'],
        rgb_se=paired_rgb_se(lit['moment'],lit['projected'],truth))
    return result, images


def primary_note(data):
    samples = data['camera']['width']*data['camera']['height']*data['camera']['samples']
    mismatches = []
    for name, check in data['primary'].items():
        if not check['exact']:
            diff = check['mismatches']
            mismatches.append(f"{LABEL[name]}的命中掩码、深度、反照率分别有 "
                              f"{diff['hit']['count']:,}、{diff['depth']['count']:,}、{diff['albedo']['count']:,} 条数值不同")
    note = (f'<strong>部分主射线校验未通过。</strong>每组 {samples:,} 条射线。'+'。'.join(mismatches)+'。'
            if mismatches else f'每组 {samples:,} 条主射线的命中掩码、深度、反照率逐样本 SHA-256 校验均与基准一致。')
    m = data['archive_max_abs']
    if max(m.values()) == 0:
        return note + '本次基准的首碰特征、法线直方图和 RGB 批次与此前 shared 存档完全一致。'
    return note + (f"本次基准与此前 shared 存档的最大绝对差分别为首碰特征 {m['features']:.3g}、"
                   f"法线直方图 {m['hist']:.3g}、RGB 批次 {m['lit']:.3g}。")


def camera_tables(data):
    rows, changes = [], []
    for name, x in data['images'].items():
        h = data['histograms'][name]
        err = ['—']*4 if name == 'mesh' else [f'{v:.6f}' for v in (
            x['coverage_mae'], x['conditional_cosine_mae'], x['hit_cosine_mae'], x['rgb']['mae'])]
        rows.append([LABEL[name], f"{x['transmission']:.5f}", f"{x['mean_normal_y']:.5f}",
                     f"{h['down_fraction']:.2%}", f"{h['tv']:.6f}", f"{h['tile_tv']:.6f}", *err])
    for name, d in data['changes'].items():
        changes.append([LABEL[name], *(f'{d[k]:+.6f}' for k in ('tv', 'tile_tv', 'coverage_mae',
                                        'conditional_cosine_mae', 'hit_cosine_mae')),
                        f"{d['rgb_delta']:+.6f} ± {d['rgb_se']:.6f}"])
    return (table(['采样方式', '平均 T', '平均法线 Y', 'Y < −0.5', '全图 TV', '分块 TV',
                   'T MAE', 'C MAE', 'pC MAE', 'RGB MAE'], rows),
            table(['相对原条件高斯', '全图 TV', '分块 TV', 'T MAE', 'C MAE', 'pC MAE', 'RGB MAE ± SE'], changes))


def ray_tables(t):
    def mse(v):
        return f'{v:.7f}' if v >= 1.e-5 else f'{v:.3g}'

    rows, changes = [], []
    for name in LABEL:
        if name == 'mesh':
            continue
        rows.append([LABEL[name], *(mse(t['stats'][name][k]) for k in RAY_FIELDS)])
        if name != 'baseline':
            d = t['paired'][name]
            changes.append([LABEL[name], *(f"{d[k]['delta']:+.7f} ± {d[k]['se']:.7f}" for k in RAY_FIELDS)])
    return table(['采样方式', *RAY_FIELDS.values()], rows), table(['相对原条件高斯', *RAY_FIELDS.values()], changes)


def viewer(data, images):
    buttons = ''.join(f'<button type="button">{title}</button>' for title, _ in PANELS)
    cards = []
    for k, x in data['images'].items():
        caption = ('网格参考' if k == 'mesh' else
                   f"C MAE {x['conditional_cosine_mae']:.5f}　RGB MAE {x['rgb']['mae']:.5f}")
        cards.append(f'<figure><figcaption>{LABEL[k]}</figcaption><img alt="{LABEL[k]}"><small>{caption}</small></figure>')
    return f"""
<section><h2>同一相机下的首碰法线和外观</h2>
<div class="controls">{buttons}</div><p id="note"></p>
<div class="cards">{''.join(cards)}</div></section>
<script>
const images = {json.dumps(list(images.values()))};
const notes = {json.dumps([s for _, s in PANELS])};
const buttons = [...document.querySelectorAll('button')];
function show(i) {{
  buttons.forEach((b,k)=>b.setAttribute('aria-pressed', String(i===k)));
  document.getElementById('note').textContent = notes[i];
  document.querySelectorAll('figure').forEach((el,k)=>{{
    const image = el.querySelector('img');
    image.alt = el.querySelector('figcaption').textContent + ' · ' + buttons[i].textContent;
    image.src = images[k][i];
  }});
}}
buttons.forEach((button,i)=>button.onclick=()=>show(i));
show(0);
</script>"""


def document(data, images):
    camera, dc = camera_tables(data)
    t, a, b = data['rays'], data['axes'], data['images']['baseline']
    diag = t['diagnostics']
    moment = data['images']['moment']
    h = data['histograms']
    pair = data['projected_vs_moment']
    rays, dr = ray_tables(t)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · 横向梯度补采样</title><style>{STYLE}
@media(min-width:1100px){{.cards{{grid-template-columns:repeat(4,1fr)}}}}
@media(min-width:701px) and (max-width:1099px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body>
<header>isBayCedar　·　196³　·　40 × 25　·　2048 spp　·　目标深度每体素 {data['camera']['voxel_in_pixels']:.2f} 像素</header>
<h1>固定沿线首碰，改变横向梯度能改善多少？</h1>
<p><strong>用叶片主轴二阶矩和零先验均值做条件采样</strong>　相对原补采样，法线 TV 从 {h['baseline']['tv']:.5f} 变为 {h['moment']['tv']:.5f}，线性 RGB MAE 从 {b['rgb']['mae']:.5f} 变为 {moment['rgb']['mae']:.5f}。独立射线上，32 个光照方向的首碰受光 MSE 从 {t['stats']['baseline']['lambert_mse']:.5f} 变为 {t['stats']['moment']['lambert_mse']:.5f}。</p>
<p>改用投影加权直接抽主轴，相对上述二阶矩组的 RGB MAE 差为 {pair['rgb_delta']:+.6f} ± {pair['rgb_se']:.6f}，法线 TV 为 {h['projected']['tv']:.5f}。切换到法线直方图可以检查受光与法线分布的差异。</p>
<p>沿用共享均值和振幅的双分量 GPIS，两个方向核、混合概率、材质和格距 Δ = 0.5 ℓₘᵢₙ 均固定。逐段求解三次多项式得到首碰与沿线斜率 s 后，只改变垂直于单位射线方向 d 的梯度分量。所有组都要求原始梯度 g 满足 d·g = s，随后再归一化并使法线朝向射线起点。</p>
<p id="delta">{primary_note(data)}</p>
{viewer(data, images)}
<section><h2>几种补采样方式</h2>
<p>原条件高斯使用当前 GP 沿链式法则得到的确定性梯度项和局部协方差 σ²Q，按斜率 s 做条件采样。仅条件均值组在条件化后去掉随机项。零均值组在条件化前去掉确定性梯度项，条件均值仍然依赖 s。</p>
<p>其余四组复用 {a['train_hits']:,} 个训练首碰的无向法线聚类。树冠 {a['nodes']:,} 个节点中，{a['observed']:,} 个有可用方向，{a['both']:,} 个有两簇观测。取首碰周围八个节点的至多 16 条单位主轴 aᵢ，用节点三线性权重乘节点内簇占比得到 wᵢ。</p>
<ul><li>两组主轴二阶矩都将协方差替换为 0.95 ∑ᵢ wᵢ aᵢaᵢᵀ / ∑ᵢ wᵢ + 0.05 I / 3。先保留原确定性梯度项，再设为零，分别按 s 做条件采样。</li>
<li>投影加权组按 wᵢ |d·aᵢ| 抽一条主轴，簇权重组只按 wᵢ 抽取。记 q = d·a，补全为 g = s d + s sign(q) (a − q d) / max(|q|, 0.05)。掠射时只限制横向放大量。</li></ul>
<p>局部数据不足或斜率接近零时，依赖主轴的四组回退到原条件高斯。这些改动探索给定沿线样本时可达到的法线分布，不能据此推断存在跨射线一致的三维 GP。</p></section>
<section><h2>相机图像误差</h2>
<p>p 表示命中概率，T = 1 − p。C 为命中后法线与太阳方向的正余弦均值，pC 是未计阴影的首碰受光。以网格为参考，C 的逐像素绝对误差按两组较小命中率加权。完整光照 RGB 使用线性值，受后续反弹和遮挡影响。</p>
{camera}
<p>按法线 Y 和方位角分成 12 × 24 个等立体角区间。总变差距离 TV 为归一化直方图之差的绝对值之和乘 ½。分块 TV 在各 8 × 5 像素区域内计算，再用区域内较小的命中数加权。</p>
<p><strong>只替换命中后余弦</strong>　固定原条件高斯的 p，逐像素借用网格的 C，pC MAE 从 {b['hit_cosine_mae']:.6f} 变为 {b['mesh_c_mae']:.6f}。若网格没有命中则保留原预测。该诊断使用参考图，只评估未计阴影的受光，不能给出 RGB 误差下界。</p>
<h3>与原条件高斯的配对误差变化</h3><p>负值表示误差降低。固定网格参考，对八个对应的 GPIS 批次逐对留一，得到 RGB 差值的标准误。</p>
{dc}</section>
<section><h2>独立多方向射线</h2>
<p>在 {t['valid']:,} 条有效射线上，共用一维 GP 的全段透射率 Brier 分数为 {t['full_brier']:.7f}。其中 {t['outside']:,} 条外部起点射线参与受光测试，每条使用 {t['pairs']} 对对偶样本和 {t['probes']} 个照明方向，另列太阳方向。射线测试在有限区间上积分，图像由 Falcor 三次求交得到。</p>
<p>pC 均方误差采用不同样本对之间的误差乘积。C 先合并样本再除以命中概率，受有限样本影响。分别统计全部 {t['mesh_hits']:,} 条网格命中射线和其中预测命中概率至少 0.02 的 {t['supported']:,} 条射线。若预测没有命中，C 记为零，即便借用网格法线也会留下误差。</p>
{rays}
<p>独立射线另测单位迹组。在零均值和原协方差的基础上，将 σ²Q 的迹归一到 1，和同为单位迹的主轴二阶矩比较，可进一步考察方向分布。以上测试固定一个场景和一个体素分辨率。独立射线检验方向泛化，相机图像只覆盖一个视角。</p>
<p><strong>最后三行使用测试真值。</strong>在网格命中的射线上，依次选限幅并定向后最接近网格法线的可用主轴、直接借用网格法线并保留 0.05 限幅、直接借用且去掉 0.05 限幅。网格未命中时仍用基准。它们用于区分主轴覆盖、抽样选择和掠射限制的影响，无法在未知网格法线时直接使用。</p>
<p>两个分量共评估 {diag['intervals']:,} 个带首碰概率的区间样本。各组 |d·g − s| / (1 + ‖g‖) 的最大值为 {max(diag['max_axial_error'].values()):.3g}。按首碰概率质量加权，主轴数据不足或斜率接近零占 {diag['fallback']:.4%}。对其余样本，投影加权和簇权重触发掠射限幅的比例分别为 {diag['projected_capped']:.3%} 和 {diag['flat_capped']:.3%}。</p>
<h3>独立射线的配对误差变化</h3><p>各组减去原条件高斯。± 后的标准误按来源节点分组计算，未计重复训练、不同相机与场景的差异。</p>
{dr}</section></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=DEFAULT)
    work = parser.parse_args().work
    data, images = collect(work)
    html = document(data, images)
    (work/'metrics.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    (work/'report.html').write_text(html, encoding='utf-8')
    print(primary_note(data))
    print('model T_MAE TV tile_TV C_MAE pC_MAE RGB_MAE')
    for name in MODES:
        x, h = data['images'][name], data['histograms'][name]
        print(name, *(f'{v:.7f}' for v in (x['coverage_mae'], h['tv'], h['tile_tv'],
                                            x['conditional_cosine_mae'], x['hit_cosine_mae'], x['rgb']['mae'])))
    print(work/'report.html')


if __name__ == '__main__':
    main()
