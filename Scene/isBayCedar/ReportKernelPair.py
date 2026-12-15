"""Offline Bay Cedar comparison of a sum of two directional kernels with single kernels.

Run after TestJointNormal and ValidateJointNormal. Requires NumPy only.
"""
import argparse
from html import escape
import json
from pathlib import Path
import re

import numpy as np

from ReportNormalLimit import BASE, VIEWS, plates, read, summarize
from ReportVisibilityFit import table
from ValidateJointNormal import CHECK, KEY, REFERENCES, evaluate, gpis, load_control, paired_rgb_se


SINGLE = REFERENCES.parent/'normal-limit-196'
LABELS = dict(mesh='三角网格 PT', original='原透射率场', wide_joint='单核 · 联合',
              pair_joint='双核 · 联合', joint_avg='联合双核 · 合并为单核',
              wide_cond='单核 · 条件受光', pair_cond='双核 · 条件受光',
              pair_avg='条件双核 · 合并为单核', equal='双核 · 相同精度')
MATCH = dict(pair_joint='wide_joint', joint_avg='pair_joint', pair_cond='wide_cond',
             pair_avg='pair_cond', equal='wide_joint')


def tensors(root, active, *, additive=True):
    """Read the same ZYX grid of six independent tensor components for both kernels."""
    def unpack(file):
        q = np.memmap(file, mode='r', dtype='<f4').reshape(len(active),6)[active].astype(float)
        return q[:,[[0,3,4],[3,1,5],[4,5,2]]]

    a,b = (unpack(root/'fitted'/k) for k in ('precision.f32','precision2.f32'))
    def stats(x):
        eig = np.linalg.eigvalsh(x)
        if not np.isfinite(eig).all() or eig.min() <= 0:
            raise ValueError(f'Invalid precision in {root}')
        lengths = 1./np.sqrt(eig)
        if lengths.max()>2.0002 or lengths.min()<.31996:
            raise ValueError(f'Invalid correlation length in {root}')
        return dict(shortest_p50=float(np.median(lengths[:,-1])),
                    longest_p50=float(np.median(lengths[:,0])),
                    longest_p95=float(np.quantile(lengths[:,0],.95)))

    norm = lambda x: np.linalg.norm(x, axis=(1,2))
    gap = 2*norm(a-b)/(norm(a)+norm(b))
    result = dict(nodes=len(a), first=stats(a), second=stats(b),
                  relative_frobenius_p50=float(np.median(gap)),
                  relative_frobenius_p95=float(np.quantile(gap,.95)),
                  fraction_above_01=float(np.mean(gap>.1)))
    if not additive:
        return result  # The lag comparison assumes a sum with equal variances.
    # A local, continuous-kernel diagnostic. Matching the variance and second
    # derivative at the origin still permits a nonzero correlation gap.
    i = np.arange(32)
    phi = i*(np.pi*(3.-np.sqrt(5.))) + 1.872
    y = 1-2*(i+.5)/len(i)
    s = np.sqrt(1.-y*y)
    dirs = np.column_stack((s*np.cos(phi),y,s*np.sin(phi)))
    total = np.zeros(2)
    for k in range(0,len(a),8192):
        qa,qb = (np.einsum('nij,di,dj->nd',q[k:k+8192],dirs,dirs) for q in (a,b))
        # (u+v)/2 - sqrt(uv) = (sqrt(u)-sqrt(v))²/2.
        for j,r in enumerate((.5,1.)):
            total[j] += .5*np.square(np.exp(-.25*r*r*qa)-np.exp(-.25*r*r*qb)).sum()
    result['local_rho_gap'] = dict(zip(('half_h','one_h'),(total/(len(a)*len(dirs))).tolist()))
    return result


def capture(path, shape):
    meta = read(path/'capture.json')
    if (meta['seed']!=20261024+98765 or meta['spp']<=0 or meta['spp']%8
            or not all(np.allclose(meta['camera'][k],v) for k,v in shape.items() if k!='samples')):
        raise ValueError(f'Unexpected camera, samples or seed in {path}')
    with np.load(path/'primary.npz') as file:
        if int(file['spp'])!=meta['spp']:
            raise ValueError(f'Inconsistent sample counts in {path}')
        feat = file['features']
    return feat,np.load(path/'lit.npy').astype(float),meta['spp']


def collect(work):
    rays = read(work/'test.json')
    mesh = load_control(REFERENCES,KEY,'original')
    vis = load_control(REFERENCES,KEY,'gpis')
    shape = read(CHECK/'lit.json')[KEY]
    if not (int(mesh['spp'])==int(vis['spp'])==shape['samples']==2048
            and (shape['width'],shape['height'])==(40,25)):
        raise ValueError('Expected the archived 40 x 25 reference with 2048 spp')
    ref,truth = mesh['features'],mesh['rgb']
    active = np.memmap(BASE/'sigma.f32',mode='r',dtype='<f4')>.1*read(BASE/'field.json')['voxel_size']
    result = dict(mesh=summarize(ref,ref),images={},kernels={},relative={},rays=rays,skipped=[])
    figures = dict(mesh=plates(ref,truth,ref,truth))
    batches = {}
    captures = {p.parent.name:p.parent for p in sorted((work/'validation').glob('*/capture.json'))}
    for key in ('wide_joint','wide_cond'):
        captures.setdefault(key,SINGLE/'validation'/key)
    order = dict.fromkeys([*list(LABELS)[1:], *rays['stats'], *captures])
    for key in order:
        if key=='mesh' or not re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9_.-]*',key):
            raise ValueError(f'Unexpected model name {key!r}')
        root = work/key
        if (root/'fitted/precision2.f32').exists():
            result['kernels'][key] = tensors(root,active)
        if key=='original':
            feat,lit,spp = vis['features'],gpis(CHECK,KEY,'fitted','lit',shape),shape['samples']
        elif key in captures and (captures[key]/'capture.json').is_file():
            feat,lit,spp = capture(captures[key],shape)
        else:
            if key in rays['stats']:
                result['skipped'].append(key)
            continue
        stats = evaluate(feat,lit,mesh)
        stats.update(summarize(feat,ref),spp=spp)
        result['images'][key] = stats
        batches[key] = lit
        figures[key] = plates(feat,lit.mean(0),ref,truth)

    images = result['images']
    for name,base in MATCH.items():
        if name not in images or base not in images:
            continue
        a,b = images[base],images[name]
        se = paired_rgb_se(batches[base],batches[name],truth) if a['spp']==b['spp'] else None
        delta = {k:b[k]-a[k] for k in ('coverage_mae','conditional_cosine_mae','hit_cosine_mae',
                                       'hit_normal_mae','transmission','sun_given_hit','mean_normal_y')}
        result['relative'][name] = dict(base=base,rgb_delta=b['rgb']['mae']-a['rgb']['mae'],
                                        rgb_se=se,**delta)
    return result,figures


def document(result,figures):
    def label(key):
        return escape(LABELS.get(key,key))

    def fmt(*values):
        return [f'{v:.6f}' for v in values]

    m = result['mesh']
    image_rows = [[label('mesh'),2048,*fmt(m['transmission'],m['sun_given_hit'],m['mean_normal_y']),*['—']*5]]
    for key,x in result['images'].items():
        image_rows.append([label(key),x['spp'],*fmt(x['transmission'],x['sun_given_hit'],x['mean_normal_y'],
            x['coverage_mae'],x['conditional_cosine_mae'],x['hit_cosine_mae'],x['hit_normal_mae'],x['rgb']['mae'])])

    def pm(delta,se):
        return f'{delta:+.6f} ± {se:.6f}' if se is not None else f'{delta:+.6f}'

    changes = []
    for name,d in result['relative'].items():
        changes.append([label(name)+' 减 '+label(d['base']),
                        *(f'{d[k]:+.6f}' for k in ('coverage_mae','conditional_cosine_mae','hit_cosine_mae','hit_normal_mae')),
                        pm(d['rgb_delta'],d['rgb_se'])])
    fields = []
    for key,q in result['kernels'].items():
        def ell(j):
            v = q[j]
            return f"{v['shortest_p50']:.3f} / {v['longest_p50']:.3f} / {v['longest_p95']:.3f}"
        fields.append([label(key),f"{q['nodes']:,}",ell('first'),ell('second'),
                       f"{q['relative_frobenius_p50']:.3f} / {q['relative_frobenius_p95']:.3f}",
                       f"{q['fraction_above_01']:.1%}",*fmt(q['local_rho_gap']['half_h'],q['local_rho_gap']['one_h'])])

    test = result['rays']
    raw,paired = [],[]
    for k,s in test['stats'].items():
        raw.append([label(k),*fmt(s['transmission'],s['weighted_score'],s['lambert_mse'],
                                  s['centered_mse'],s['sun_mse'],s['conditional_mse']),
                    f"{s['low_mass_fraction']:.2%}"])
    for key,base in MATCH.items():
        d = test['paired'].get(base,{}).get(key)
        if d:
            paired.append([label(key)+' 减 '+label(base),
                           *(pm(d[k]['delta'],d[k]['se']) for k in ('weighted_score','lambert_mse','conditional_mse'))])
    modes = ''.join(f'<button onclick="show({j})">{v[0]}</button>' for j,v in enumerate(VIEWS))
    panels = ''.join(f'<figure><figcaption>{label(k)}</figcaption><img alt="{label(k)}"></figure>' for k in figures)
    warn = ''
    if result['skipped']:
        warn = '<p>尚缺相机结果的模型包括 '+'、'.join(map(label,result['skipped']))+'。</p>'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · 单核和双核几何</title><style>
body{{max-width:1380px;margin:auto;padding:3%;color:#143b33;background:#f3f6ef;font:16px/1.65 system-ui,sans-serif}}
h1,h2,figure{{margin:0}}h2{{font-size:21px}}p{{color:#415e55}}
section{{background:white;padding:20px;border:1px solid #d5e3dd;border-radius:14px;margin:18px 0}}
.photos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,284px),1fr));gap:14px}}
img{{width:100%;image-rendering:pixelated}}figcaption{{font-weight:600;margin:6px 0}}
button{{border:1px solid #bfd4cb;background:white;color:#124437;font:inherit;padding:5px 10px;margin:4px;cursor:pointer;border-radius:6px}}
button[aria-pressed=true]{{background:#09584d;color:white}}.scroll{{overflow:auto}}
table{{width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}}
td,th{{padding:8px;text-align:right;border-bottom:1px solid #d9e5e0}}td:first-child,th:first-child{{text-align:left}}
th{{background:#ebf4f0}}tr:hover{{background:#f5f8e9}}</style>
<h1>isBayCedar · 单核与双核几何场</h1>
<p>196³ 网格，40 × 25 像素近景。双核共享均值 μ 和振幅 σ，使用两套方向精度矩阵 Q₁、Q₂。
两个独立随机分量各占一半方差。主轴相关长度在 0.32h 到 2h 之间，h 为体素边长，格距固定为 0.16h。
射线上先对两个分量的场值与导数求和，再做分段三次求交。法线使用同一次几何实现。</p>{warn}
<section>{modes}<p id="note"></p><div class="photos">{panels}</div></section>
<section><h2>近景相机</h2>
<p>p 表示首碰概率，T = 1 − p。C 是命中后 max(0, n · 太阳方向) 的均值。联合组拟合 T 和 pC，条件受光组对网格命中射线拟合 C。
全图 C 与法线 Y 分量按命中次数加权。C 误差使用两种方法的共同覆盖率加权，pC 是无阴影的首碰受光，pE[n] 为命中概率乘条件法线均值。RGB 为完整光照的线性值。</p>
{table(['模型','spp','平均 T','C','法线 Y','T MAE','C MAE','pC MAE','pE[n] MAE','RGB MAE'],image_rows)}
<h2>图像配对误差变化</h2><p>负值代表误差下降。样本数相等时，RGB 列以 ± 给出一个标准误。计算时固定网格参考，对八组 GPIS 样本作配对刀切估计。
两个合并组各自固定对应双核的 μ、σ，直接用精度矩阵 (Q₁+Q₂)/2 替换两个核，未重新训练。各行给出合并后相对原双核的误差变化。
相同精度组将联合拟合的单核复制成两份。其统计分布应与该单核一致，单个噪声样本仍会不同。</p>
{table(['比较','T MAE','C MAE','pC MAE','pE[n] MAE','RGB MAE'],changes)}</section>
<section><h2>两个核是否学到了不同的几何统计</h2>
<p>按初始 σ &gt; 0.1h 选取树冠节点。长度列依次为最短主轴中位数、最长主轴中位数、最长主轴第 95 百分位，单位为 h。
D = 2‖Q₁ − Q₂‖<sub>F</sub> / (‖Q₁‖<sub>F</sub> + ‖Q₂‖<sub>F</sub>)，精度相同时为零。</p>
{table(['模型','节点数','核 1 长度','核 2 长度','D 中位数 / P95','D &gt; 0.1','Δρ(0.5h)','Δρ(h)'],fields)}
<p>固定局部参数，令 ρ(Q) = exp(−r²dᵀQd / 2)。将双核的平均相关系数减去 ρ((Q₁+Q₂)/2)，再对 32 个方向 d 与树冠节点取平均，得到 Δρ。
这个连续高斯核诊断衡量在方差与梯度二阶矩相同的情况下，两个模型在有限距离上的差异。实际渲染还包含非平稳插值和格点离散误差。</p></section>
<section><h2>独立短射线测试</h2>
<p>{test['valid']:,} 条有效射线用于透射率测试。两半和整段的 Brier 分数按 1∶1∶2 加权。
对起点满足 μ &gt; 5σ 的 {test['outside']:,} 条射线比较 {test['probes']} 个方向上的 pC，去均值列从每条射线减去所有方向的平均响应。
条件 C 仅在 {test['mesh_hits']:,} 条网格命中射线上比较，先对 {test['pairs']} 组噪声对求均值再取比值，含有限样本波动。最后一列统计估计命中概率低于 0.02 的比例。</p>
{table(['模型','整段 T','加权 Brier','多方向 MSE','去均值 MSE','太阳 MSE','条件 C MSE','低命中率占比'],raw)}
<h2>短射线配对误差变化</h2><p>± 后给出按生成节点分组的一个标准误，未计入重复训练或其他视角的变化。</p>
{table(['比较','加权 Brier','多方向 MSE','条件 C MSE'],paired)}</section>
<script>
const images={json.dumps(list(figures.values()))};
const notes={json.dumps([v[1] for v in VIEWS])};
function show(i){{
document.querySelectorAll('img').forEach((el,k)=>el.src=images[k][i]);
document.querySelectorAll('button').forEach((el,k)=>el.setAttribute('aria-pressed',String(i===k)));
document.getElementById('note').textContent=notes[i];
}}
show(0);
</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=REFERENCES.parent/'kernel-pair-196')
    work = p.parse_args().work
    result,figures = collect(work)
    html = document(result,figures)
    (work/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    (work/'report.html').write_text(html,encoding='utf-8')
    if result['skipped']:
        print('Missing captures',*result['skipped'])
    for key,v in result['images'].items():
        print(key,f"T MAE={v['coverage_mae']:.6f} C MAE={v['conditional_cosine_mae']:.6f}",
              f"pC MAE={v['hit_cosine_mae']:.6f} RGB MAE={v['rgb']['mae']:.6f}",flush=True)
    print(work/'report.html')


if __name__=='__main__':
    main()
