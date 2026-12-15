"""Offline mixture ablation, using archived and newly rendered 196^3 captures."""
import argparse
import json
from pathlib import Path

import numpy as np

from NormalHistogram import compare
from ReportKernelPair import BASE, SINGLE, capture, tensors
from ReportNormalLimit import VIEWS, plates, read, summarize
from ReportVisibilityFit import table, png
from ValidateJointNormal import CHECK, KEY, REFERENCES, evaluate, gpis, load_control, paired_rgb_se


NAMES = dict(mesh='三角网格 PT', original='仅透射率', wide_joint='单核 · 联合',
             pair_joint='双核叠加 · 联合', shared_sum='共享组参数 · 叠加',
             shared='混合 ① 共享均值', means='混合 ② 独立均值', full='混合 ③ 完整')
MODELS = ('shared','means','full')
MATCH = [('wide_joint','shared'),('shared_sum','shared'),('shared','means'),
         ('means','full'),('wide_joint','full')]
OUT = REFERENCES.parent/'mixture-196'


def parameters(root):
    cfg = read(root/'fitted/mixture.json')
    h = read(BASE/'field.json')['voxel_size']
    active = np.memmap(BASE/'sigma.f32',mode='r',dtype='<f4')>.1*h
    q = tensors(root,active,additive=False)
    def difference(key):
        other = root/'fitted'/(key+'2.f32')
        if not other.exists():
            return 0.
        a,b = [np.memmap(p,mode='r',dtype='<f4')[active].astype(float)
               for p in (root/'fitted'/(key+'.f32'),other)]
        return float(np.sqrt(np.mean((a-b)**2))/(.24*h))
    def scalar(name):
        path = root/'fitted'/(name+'.f32')
        return np.memmap(path,mode='r',dtype='<f4')[active].astype(float)
    z = np.zeros(int(active.sum()))
    if cfg['mode']!='shared':
        s = scalar('sigma')
        scale = .5*(s+scalar('sigma2')) if cfg['mode']=='full' else s
        z = np.abs(scalar('mean')-scalar('mean2'))/scale
    return dict(**cfg, tensors=q, mean_rms=difference('mean'), sigma_rms=difference('sigma'),
                separation_p50=float(np.median(z)), separation_p95=float(np.quantile(z,.95)),
                separated_fraction=float(np.mean(z>.25)))


def collect(work):
    mesh = load_control(REFERENCES,KEY,'original')
    ref,truth = mesh['features'],mesh['rgb']
    shape = read(CHECK/'lit.json')[KEY]
    if shape['samples']!=2048 or int(mesh['spp'])!=2048 or ref.shape[:2]!=(25,40):
        raise ValueError('Expected 2048 spp, detail camera')
    test = read(work/'test.json')
    result = dict(images={},histograms={},changes=[],parameters={},rays=test)
    images,lit,hists = {},{},{}
    for name in NAMES:
        if name=='mesh':
            feat,rgb = ref,truth
            stats = {}
        else:
            if name=='original':
                vis = load_control(REFERENCES,KEY,'gpis')
                feat,batches,spp = vis['features'],gpis(CHECK,KEY,'fitted','lit',shape),int(vis['spp'])
            else:
                folder = dict(wide_joint=SINGLE,pair_joint=REFERENCES.parent/'kernel-pair-196').get(name,work)
                feat,batches,spp = capture(folder/'validation'/name,shape)
            if spp!=2048:
                raise ValueError(f'Unexpected samples for {name}')
            lit[name] = batches
            rgb = batches.mean(0)
            stats = evaluate(feat,batches,mesh)
        stats.update(summarize(feat,ref))
        result['images'][name] = stats
        images[name] = plates(feat,rgb,ref,truth)
        path = work/'hist'/(name+'.npz')
        with np.load(path) as f:
            if int(f['spp'])!=2048:
                raise ValueError('Histogram sample count differs')
            np.testing.assert_allclose([float(f['coverage']),float(f['mean_y'])],
                                       [stats['coverage'],stats['mean_normal_y']],atol=1.e-6,rtol=0.)
            hists[name] = f['hist']
        result['histograms'][name] = compare(work/'hist/mesh.npz',path)
        if name in MODELS:
            pars = parameters(work/name)
            if pars['probability_first']!=test['mixtures'][name]['probability_first']:
                raise ValueError('Incorrect mixture weight')
            if (work/name/'paths.json').exists():
                pars['paths'] = read(work/name/'paths.json')
            result['parameters'][name] = pars

    # The marginal over y is included so that a wrong mean and a wrong shape
    # are visible independently. The heatmap uses a common peak for all images.
    peak = max(v.max() for v in hists.values())
    for name,hist in hists.items():
        result['histograms'][name]['marginal_y'] = hist.sum(1).tolist()
        # Bins are [-1, -5/6), ... with a boundary exactly at y = -0.5.
        result['histograms'][name]['down_fraction'] = float(hist[:3].sum())
        count = np.sqrt(hist[::-1,:,None]/peak)
        images[name].append(png(np.array([.028,.13,.15])+count*[.95,.69,.20]))
    for before,after in MATCH:
        a,b = (result['images'][key] for key in (before,after))
        diff = {key:b[key]-a[key] for key in
                ('coverage_mae','conditional_cosine_mae','hit_cosine_mae')}
        tv = result['histograms'][after]['tv']-result['histograms'][before]['tv']
        result['changes'].append(dict(before=before,after=after,**diff,tv=tv,
            rgb_delta=b['rgb']['mae']-a['rgb']['mae'],rgb_se=paired_rgb_se(lit[before],lit[after],truth)))
    return result,images


def chart(hists):
    colors = dict(mesh='#102c31',wide_joint='#82928d',shared='#207fc4',means='#a85090',full='#b74a12')
    lines,legend = [],[]
    for key,color in colors.items():
        values = hists[key]['marginal_y']
        points = ' '.join(f'{56+i*58},{235-900*v:.3f}' for i,v in enumerate(values))
        lines.append(f'<polyline stroke="{color}" fill="none" stroke-width="3" points="{points}"/>')
        legend.append(f'<span style="color:{color}">━ {NAMES[key]}</span>')
    labels = ''.join(f'<text x="{56+i*58}" y="259">{(i+.5)/6-1:.2f}</text>' for i in range(12))
    grid = ''.join(f'<path d="M32 {235-i*45}h690" stroke="#d2dcd9"/><text x="16" y="{239-i*45}">{i*5}%</text>'
                   for i in range(6))
    return ('<div class="legend">'+' '.join(legend)+'</div>'
            +'<svg role="img" aria-label="命中法线 Y 分量分布" viewBox="0 0 742 276" '
             'font-size="12" font-family="sans-serif" fill="#486264" text-anchor="middle">'
            +grid+labels+''.join(lines)+'</svg>')

def document(data,images):
    def fmt(*vals):
        return [f'{v:.6f}' for v in vals]
    rows = []
    for k,x in data['images'].items():
        n = data['histograms'][k]
        err = ['—']*4 if k=='mesh' else fmt(x['coverage_mae'],x['conditional_cosine_mae'],
                                            x['hit_cosine_mae'],x['rgb']['mae'])
        rows.append([NAMES[k],*fmt(x['transmission'],x['mean_normal_y'],x['sun_given_hit']),
                     f"{n['down_fraction']:.2%}",*fmt(n['tv'],n['tile_tv']),*err])
    fields = []
    for k,x in data['parameters'].items():
        q = x['tensors']
        fields.append([NAMES[k],*fmt(x['probability_first'],x['mean_rms'],x['sigma_rms'],
                       x['separation_p50']),f"{x['separated_fraction']:.2%}",
                       *fmt(q['relative_frobenius_p50'],q['first']['longest_p50'],q['second']['longest_p50'])])
    tests = []
    for k,x in data['rays']['stats'].items():
        tests.append([NAMES[k],*fmt(x['weighted_score'],x['lambert_mse'],x['centered_mse'],
                                     x['conditional_mse'],x['sun_mse']),f"{x['low_mass_fraction']:.2%}"])
    changes,paired = [],[]
    for x in data['changes']:
        a,b = x['before'],x['after']
        label = NAMES[b]+' 减 '+NAMES[a]
        changes.append([label,*(f'{x[k]:+.6f}' for k in
                       ('tv','coverage_mae','conditional_cosine_mae','hit_cosine_mae')),
                       f"{x['rgb_delta']:+.6f} ± {x['rgb_se']:.6f}"])
        # If the shared model supplies the baseline, reverse its paired difference.
        controls = data['rays']['paired']
        d,sign = (controls[a][b],1.) if a in controls else (controls[b][a],-1.)
        paired.append([label,*(f"{sign*d[k]['delta']:+.7f} ± {d[k]['se']:.7f}"
                        for k in ('weighted_score','lambert_mse','conditional_mse'))])
    views = VIEWS + [('法线直方图','横轴为方位角，纵轴从下到上为法线 Y 分量。所有面板使用同一颜色范围，亮度随概率质量的平方根增加。')]
    panels = ''.join(f'<figure><figcaption>{label}</figcaption><img alt="{label}" src="{images[k][0]}"></figure>'
                     for k,label in NAMES.items())
    modes = ''.join(f'<button onclick="show({i})">{v[0]}</button>' for i,v in enumerate(views))
    t = data['rays']
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · 混合高斯过程实验</title>
<style>
body{{max-width:1420px;margin:0 auto;padding:3%;color:#102c31;background:#f2f6f5;font:16px/1.65 system-ui,sans-serif}}
h1,h2,figure{{margin:0}} h1{{font-size:clamp(25px,3vw,38px)}} h2{{font-size:22px}}
p{{max-width:90ch;color:#3a565b}}.info{{letter-spacing:.08em;color:#327064;font-weight:600}}
section{{background:white;padding:22px;border:1px solid #d9e5df;border-radius:14px;margin:20px 0}}
.photos{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} img{{width:100%;image-rendering:pixelated}}
@media(max-width:1000px){{.photos{{grid-template-columns:repeat(2,1fr)}}}}@media(max-width:540px){{.photos{{grid-template-columns:1fr}}}}
figcaption{{font-weight:600;margin-bottom:6px}}button{{border:1px solid #c0d2cf;background:white;color:#124437;font:inherit;padding:4px 10px;margin:3px;cursor:pointer;border-radius:6px}}
button[aria-pressed=true]{{background:#155748;color:white}}.scroll{{overflow:auto}}
table{{width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}}
td,th{{padding:8px;text-align:right;border-bottom:1px solid #d9e5e0}}td:first-child,th:first-child{{text-align:left}}
th{{background:#ebf4f0}}tr:hover{{background:#f5f8e9}}svg{{display:block;max-width:900px;margin:12px auto}}
.legend{{display:flex;gap:18px;flex-wrap:wrap;justify-content:center}}
</style>
<div class="info">isBayCedar / Lattice GPIS　·　196³　·　40 × 25　·　2048 spp</div>
<h1>混合高斯过程对首碰法线的影响</h1>
<p>每条相机路径选择一个 GP，并将选择沿用到阴影和反弹。① 两分量共享 μ、σ，分别学习方向矩阵。
② 再放开 μ。③ 进一步放开 σ 和全局混合权重。材质相同，格距固定在最短相关长度的一半。三组均从相同的法线聚类初始化，拟合透射率和首碰受光三轮。</p>
<section>{modes}<p id="note"></p><div class="photos">{panels}</div></section>
<section><h2>近景与方向分布</h2>
<p>T 为平均透射率，p 为首碰概率，C 为命中后面向太阳的正余弦均值。pC 包含可见性。后四列为逐像素平均绝对误差，C 按共同覆盖率加权。RGB 来自完整光照的线性值。</p>
{table(['模型','平均 T','法线 Y','平均 C','Y < −0.5','全图 TV','分块 TV','T MAE','C MAE','pC MAE','RGB MAE'],rows)}
<p>首碰法线按 Y 分量和方位角分成 12 × 24 个等立体角区间。TV 为两个归一化直方图之差的绝对值之和乘 0.5，越小越接近。分块 TV 在 8 × 5 像素块内计算，再按两种方法的较小命中数加权。下图为边缘分布，横轴是法线 Y 分箱中心，纵轴是命中占比。</p>
{chart(data['histograms'])}
<h2>配对误差变化</h2><p>负值表示误差下降。共享组参数叠加使用 ① 的全部参数，把两份噪声各取一半方差后相加。这个对照固定了训练结果。单核和早期双核使用旧初始化，跨训练的变化也会受到初始化与随机采样的影响。RGB 标准误固定网格参考，对八组 GPIS 样本做配对刀切估计。</p>
{table(['比较','全图 TV','T MAE','C MAE','pC MAE','RGB MAE ± SE'],changes)}</section>
<section><h2>独立射线测试</h2><p>对 {t['valid']:,} 条有效测试射线计算两半段和全段透射率的加权 Brier 分数，三者权重为 1∶1∶2。对 {t['outside']:,} 条外部起点射线计算 {t['probes']} 个方向的 pC，另测场景太阳方向。对其中 {t['mesh_hits']:,} 条网格命中射线计算条件 C，先合并命中概率和受光矩再求比，含有限样本波动。去均值列在每条射线上减去所有方向的平均响应。低概率指估计进入概率低于 0.02。</p>
{table(['模型','加权 Brier','pC MSE','去均值 MSE','C MSE','太阳 MSE','低概率'],tests)}
<p>± 后为按来源节点分组的配对标准误，未包含重复训练、其他场景和视角的变化。</p>
{table(['比较','加权 Brier','pC MSE','C MSE'],paired)}</section>
<section><h2>两个分量实际学到的差异</h2>
<p>π 为选择第一分量的全局概率。μ 和 σ 两列是两分量在树冠节点上的均方根差，单位为初始振幅 0.24h。精度差为 2‖Q₁ − Q₂‖<sub>F</sub> / (‖Q₁‖<sub>F</sub> + ‖Q₂‖<sub>F</sub>) 的中位数。最后两列给出各分量最长主轴相关长度的中位数，单位为体素宽度 h。</p>
<p>令 D = 2 |μ₁ − μ₂| / (σ₁ + σ₂)，衡量两个分量的均值相隔多少个局部标准差。</p>
{table(['模型','π','μ 差','σ 差','D 中位数','D > 0.25','精度差','分量 1 长度','分量 2 长度'],fields)}
<p>横向梯度沿用单核的局部条件采样。训练对有限检测区间做投影积分，Falcor 沿线对每段三次多项式求交。该实验限于一个场景的近景相机。</p></section>
<script>
const images={json.dumps(list(images.values()))};
const notes={json.dumps([v[1] for v in views])};
function show(i){{
document.querySelectorAll('img').forEach((el,k)=>el.src=images[k][i]);
document.querySelectorAll('button').forEach((el,k)=>el.setAttribute('aria-pressed',String(i===k)));
document.getElementById('note').textContent=notes[i];
}}
show(0);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=OUT)
    work = parser.parse_args().work
    result,images = collect(work)
    html = document(result,images)
    (work/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    (work/'report.html').write_text(html,encoding='utf-8')
    for k,x in result['images'].items():
        if k!='mesh':
            print(k, *(f'{v:.7f}' for v in (x['coverage_mae'],result['histograms'][k]['tv'],
                                           x['conditional_cosine_mae'],x['hit_cosine_mae'],x['rgb']['mae'])))
    print(work/'report.html')


if __name__=='__main__':
    main()
