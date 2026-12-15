"""Report Bay Cedar first-hit response limits from existing captures, with NumPy only."""
import argparse
from html import escape
import json
from pathlib import Path
import re

import numpy as np

from ValidateJointNormal import CHECK, KEY, REFERENCES, evaluate, gpis, load_control, paired_rgb_se
from ReportVisibilityFit import png, table

PREVIOUS = REFERENCES.parent / 'joint-normal-196'
BASE = REFERENCES.parent / 'visibility-fit-196/base'
LABELS = dict(original='原透射率场', tensor='0.55h · 联合', narrow_n='0.55h · 受光',
              wide_joint='2h · 联合', wide_n='2h · 受光', wide_long='2h · 受光加训',
              wide_cond='2h · 条件受光',clamped='条件受光 · 事后截到 0.55h',forced='2h · 法线指定主轴')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lengths(root, active):
    """Principal lengths at the same trainable nodes, excluding both wood and vacuum."""
    packed = root/'fitted/precision.f32'
    if not packed.is_file():
        return None
    fit = read(root/'fit.json')
    config = fit['config']
    training = fit.get('conditional_train', [])
    upper = config.get('max_ell', .55)
    grid = np.memmap(packed, dtype='<f4', mode='r').reshape(len(active), 6)
    q = grid[active].astype(np.float64)
    eig = np.linalg.eigvalsh(q[:, [[0, 3, 4], [3, 1, 5], [4, 5, 2]]])
    if not np.isfinite(eig).all() or eig.min() <= 0:
        raise ValueError(f'Invalid directional precision in {packed}')
    longest = 1 / np.sqrt(eig[:, 0])
    if longest.max() > upper * 1.0001:
        raise ValueError(f'Principal length exceeds declared bound in {packed}')
    p50, p90, p95, p99 = np.quantile(longest, [.5, .9, .95, .99])
    # The float32 matrix export rounds eigenvalues at the .55 h clamp.
    return dict(nodes=len(q), max_ell=upper, epochs=config['epochs'],
                visibility_weight=config.get('visibility_weight', 1), response_weight=config['weight'],
                conditional=config.get('conditional',False), lr=config['lr'],
                regularization=config.get('regularization',1),
                conditional_used=sum(c['used'] for c in training),
                conditional_eligible=sum(c['eligible'] for c in training),
                p50=p50, p90=p90, p95=p95, p99=p99, maximum=longest.max(),
                frac_ge_055=(longest >= .55-1.e-6).mean(), frac_ge_1=(longest >= 1.-1.e-6).mean(),
                frac_near_ceiling=(longest >= .99*upper).mean())


def conditional(features):
    p = features[..., 0]
    return np.divide(features, p[..., None], out=np.zeros_like(features), where=p[..., None] > 0)


def summarize(feat, ref):
    """Hold each pixel's conditional response constant while swapping the hit probability."""
    p, pm = feat[..., 0], ref[..., 0]
    response, target = feat[..., 4], ref[..., 4]
    c, cm = conditional(feat)[..., 4], conditional(ref)[..., 4]
    # Leave the prediction unchanged if the requested conditional is unobserved.
    fixed_p = np.where(p>0, pm*c, response)
    fixed_c = np.where(pm>0, p*cm, response)
    overlap = np.minimum(p, pm)
    if overlap.sum() <= 0:
        raise ValueError('Camera views have no common coverage')
    error = np.abs(response-target).mean()
    p_error = np.abs(fixed_p-target).mean()
    avg_n = (feat[..., 8:11].sum((0,1))/p.sum()).tolist()
    return dict(coverage=p.mean(), transmission=1-p.mean(), sun_given_hit=response.sum()/p.sum(),
                normal_given_hit=avg_n, mean_normal_y=avg_n[1],
                conditional_cosine_mae=(overlap*np.abs(c-cm)).sum()/overlap.sum(),
                mesh_p_mae=p_error, mesh_c_mae=np.abs(fixed_c-target).mean(),
                mesh_p_remaining=p_error/error if error else None,
                mesh_only_pixels=int(((pm>0)&(p==0)).sum()), gpis_only_pixels=int(((p>0)&(pm==0)).sum()))


VIEWS = [
    ('完整光照', '统一显示映射为 (x / (1 + x)) 的 1/2.2 次幂。原图为 40 × 25 像素，以最近邻放大。'),
    ('透射率', '线性灰度。白色表示完全透射，黑色表示完全遮挡。'),
    ('首碰受光', '灰度为 pC，包含命中概率。'),
    ('命中后余弦', '灰度为逐像素的条件均值 C。无命中时显示深蓝。'),
    ('命中后法线 Y', '灰度为 0.5 + 0.5 E[nᵧ | 命中]，深色表示向下。无命中时显示深蓝。'),
    ('RGB 误差', '逐像素平均线性 RGB 绝对误差。数值越大，颜色越亮。'),
    ('透射率偏差', '橙色偏高，蓝色偏低，偏差绝对值达到 0.1 时满色。'),
    ('受光偏差', '橙色偏高，蓝色偏低，偏差绝对值达到 0.25 时满色。'),
    ('替换命中率后的受光偏差', '使用网格的 p，保留 GPIS 的 C。与受光偏差采用相同色标。'),
]


def plates(feat, rgb, ref, truth):
    def gray(x, mask=False):
        a = np.repeat(x[..., None], 3, axis=2)
        if mask:
            a[p==0] = [.03, .10, .22]
        return png(a)

    def signed(x, scale):
        a = np.clip(x[..., None]*scale, -1., 1.)
        return png(.035+np.maximum(a, 0)*[.96,.44,.04]+np.maximum(-a, 0)*[.02,.65,.94])

    p = feat[..., 0]
    c = conditional(feat)
    col = rgb.clip(min=0)
    err = np.abs(rgb-truth).mean(2,keepdims=True)
    fixed = np.where(p>0, ref[..., 0]*c[..., 4], feat[..., 4])
    return [png((col/(1+col))**(1/2.2)), gray(1-p), gray(feat[..., 4]), gray(c[..., 4],True),
            gray(.5+.5*c[..., 9],True), png(.035+err*[9.,5.,2.]), signed(ref[..., 0]-p, 10),
            signed(feat[..., 4]-ref[..., 4], 4), signed(fixed-ref[..., 4], 4)]


def collect(work):
    test = read(work/'test.json')
    mesh = load_control(REFERENCES, KEY, 'original')
    vis = load_control(REFERENCES, KEY, 'gpis')
    shape = read(CHECK/'lit.json')[KEY]
    if not (int(mesh['spp']) == int(vis['spp']) == shape['samples'] == 2048
            and (shape['width'],shape['height']) == (40,25)):
        raise ValueError('Expected a 40 x 25 reference at 2048 spp')
    ref, truth = mesh['features'], mesh['rgb']
    baseline = gpis(CHECK, KEY, 'fitted', 'lit', shape)
    seed = 20261024 + 98765  # Archived 196-detail high-spp sequence.
    info = read(BASE/'field.json')
    active = np.memmap(BASE/'sigma.f32',mode='r',dtype='<f4') > .1*info['voxel_size']
    result = dict(mesh=summarize(ref,ref), images={}, kernels={}, rays=test, skipped=[])
    figures = {'mesh':plates(ref,truth,ref,truth)}
    names = dict.fromkeys([*LABELS, *test['stats']])
    for name in names:
        if name not in test['stats']:
            continue
        if name == 'original':
            feat, batches = vis['features'], baseline
        else:
            if name == 'mesh' or not re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9_.-]*',name):
                raise ValueError('Unexpected candidate name')
            root = work
            if name == 'tensor' and not (work/'validation/tensor/capture.json').exists():
                root = PREVIOUS
            capture = root/'validation'/name
            if not (capture/'capture.json').exists():
                result['skipped'].append(name)
                continue
            meta = read(capture/'capture.json')
            camera = meta['camera']
            if (meta['spp'] != 2048 or meta['seed'] != seed
                    or not all(np.allclose(camera[k],v) for k,v in shape.items() if k!='samples')):
                raise ValueError(f'Inconsistent sample count, seed or camera for {name}')
            batches = np.load(capture/'lit.npy').astype(float)
            with np.load(capture/'primary.npz') as data:
                if int(data['spp']) != meta['spp']:
                    raise ValueError(f'Guide sample mismatch for {name}')
                feat = data['features']
            fit_dir = root/name
            if name=='tensor' and not (fit_dir/'fit.json').is_file():
                fit_dir = PREVIOUS/name
            spec = lengths(fit_dir, active)
            if spec is not None:
                result['kernels'][name] = spec
        record = evaluate(feat,batches,mesh)
        record.update(summarize(feat,ref))
        record['rgb_delta_vs_original'] = record['rgb']['mae']-np.abs(baseline.mean(0)-truth).mean()
        record['rgb_delta_se'] = paired_rgb_se(baseline,batches,truth)
        result['images'][name] = record
        figures[name] = plates(feat,batches.mean(0),ref,truth)
    return result,figures


def document(result,figures):
    m = result['mesh']
    test = result['rays']
    names = {k:escape(LABELS.get(k,k)) for k in result['images']}
    fmt = lambda *values: [f'{v:.6f}' for v in values]
    view = [['三角网格 PT', *fmt(m['transmission']), '—', *fmt(m['sun_given_hit'], m['mean_normal_y']), '—','—','—']]
    swap, ray, spec = [], [], []
    for key,name in names.items():
        r = result['images'][key]
        view.append([name,*fmt(r['transmission'],r['coverage_mae'],r['sun_given_hit'],r['mean_normal_y'],
                                r['hit_cosine_mae'],r['hit_normal_mae'],r['rgb']['mae'])])
        remaining = r['mesh_p_remaining']
        swap.append([name,*fmt(r['conditional_cosine_mae'],r['hit_cosine_mae'],r['mesh_p_mae'],r['mesh_c_mae']),
                     f'{remaining:.2%}' if remaining is not None else '—',r['mesh_only_pixels'],r['gpis_only_pixels']])
        a = test['stats'][key]
        ray.append([name,*fmt(a['transmission'],a['weighted_score'],a['lambert_mse'],a['centered_mse'],
                              a['sun_mse'],a['conditional_mse']),f"{a['low_mass_fraction']:.2%}"])
        if key in result['kernels']:
            q = result['kernels'][key]
            spec.append([name,q['epochs'],f"{q['lr']:g}",f"{q['regularization']:g}",
                         f"{q['visibility_weight']:g} / {q['response_weight']:g}",
                         f"{q['max_ell']:g}",*(f"{q[k]:.3f}" for k in ('p50','p95','p99','maximum')),
                         *(f"{q[k]:.2%}" for k in ('frac_ge_055','frac_ge_1','frac_near_ceiling'))])
    labels = ['三角网格 PT',*names.values()]
    special = ''
    if 'wide_long' in names:
        special += '受光加训组继续使用 pC 目标，并增加优化强度。'
    if 'forced' in names:
        special += ('法线指定主轴组固定原透射率场的 μ、σ，在有观测的节点上沿法线二阶矩的主方向取 0.32h，'
                    '其余两轴取 2h。该组不做迭代优化。')
    if 'wide_cond' in names:
        special += ('条件受光组仅在网格命中的短射线上拟合条件均值 C，用首碰受光矩除以估计的命中概率。'
                    '两半噪声样本中任一半估计的命中概率低于 0.02 时跳过该训练样本。这个比值估计在有限样本下有偏。')
        cond = result['kernels'].get('wide_cond',{})
        if cond.get('conditional_eligible'):
            special += f"各轮累计保留了 {cond['conditional_used'] / cond['conditional_eligible']:.1%} 的网格命中样本。"
    if 'clamped' in names:
        special += '事后截断组沿用条件受光组的均值、振幅和主轴方向，仅将过长的主轴相关长度缩短到 0.55h，没有重新训练。'
    paired = []
    for a,b in [('tensor','wide_joint'),('narrow_n','wide_n'),('wide_n','wide_long'),
                ('wide_n','wide_cond'),('wide_cond','clamped')]:
        step = test['paired'].get(a,{}).get(b)
        if step and a in names and b in names:
            def delta(k):
                return f"{step[k]['delta']:+.6f} ± {step[k]['se']:.6f}"
            paired.append([names[b]+' 减 '+names[a],delta('weighted_score'),delta('lambert_mse'),delta('conditional_mse')])
    buttons = ''.join(f'<button onclick="show({i})">{title}</button>' for i,(title,_) in enumerate(VIEWS))
    cells = ''.join(f'<figure><figcaption>{name}</figcaption><img alt="{name}"></figure>' for name in labels)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>isBayCedar · GPIS 法线表达能力</title><style>
body{{max-width:1210px;margin:auto;padding:3%;color:#153a33;background:#f3f6ef;font:16px/1.65 system-ui,sans-serif}}
h1,h2,figure{{margin:0}}h2{{font-size:21px}}p,small{{color:#455e57}}
section{{background:#fff;border:1px solid #d7e4de;border-radius:12px;margin:15px 0;padding:18px}}
.photos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:12px}}
img{{width:100%;image-rendering:pixelated}}figcaption{{font-weight:600;margin:6px 0}}
button{{font:inherit;border:1px solid #c4d5cd;background:white;color:#124437;border-radius:6px;padding:4px 10px;cursor:pointer;margin:3px}}
button[aria-pressed=true]{{background:#09584d;color:white}}.scroll{{overflow:auto}}
table{{width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}}
td,th{{padding:8px;text-align:right;border-bottom:1px solid #d9e5e0}}td:first-child,th:first-child{{text-align:left}}
th{{background:#ebf4f0}}tr:hover{{background:#f5f8e9}}</style>
<h1>isBayCedar · 相关长度上限与首碰法线</h1>
<p>196³ 网格，40 × 25 近景，2048 spp。h 为体素边长，格距固定为 0.16h。
联合组同时拟合透射率与首碰受光 pC，受光组只保留 pC 目标。{special}图像使用 Falcor 的分段三次求交器。</p>
<section>{buttons}<p id="note"></p><div class="photos">{cells}</div></section>
<section><h2>近景相机</h2>
<p>每像素的命中概率为 p，透射率 T = 1 − p，条件受光余弦 C = E[max(0, n · 太阳方向) | 命中]。
表中 C 和 nᵧ 为按命中次数加权的全图均值，nᵧ 越负表示越偏向下。pC 衡量未计阴影的首碰受光，pE[n | 命中] 误差按分量平均。
RGB 误差在完整光照的线性空间中计算。</p>
{table(['方法','平均 T','T MAE','C','nᵧ','pC MAE','pE[n | 命中] MAE','RGB MAE'],view)}</section>
<section><h2>替换命中概率或条件受光</h2>
<p>逐像素将 p 或 C 替换为三角网格参考，另一项来自 GPIS。剩余比例为替换 p 后的 pC 误差除以原误差。
缺少所需条件均值的像素保留原响应，末两列给出仅一方命中的像素数。
C 的 MAE 以两者命中概率的较小值加权。这是对已有像素统计量的诊断，不包含阴影和后续反弹。</p>
{table(['方法','C MAE','原 pC MAE','换 p 后 MAE','换 C 后 MAE','换 p 后剩余','仅网格','仅 GPIS'],swap)}</section>
<section><h2>实际拟合的主轴相关长度</h2>
<p>取原场满足 σ &gt; 0.1h 的树冠节点。每个节点用精度矩阵最小特征值的平方根倒数作为最长主轴长度。表中长度以 h 为单位。
最后一列统计达到各组上限 99% 的节点比例。正则系数相对原联合拟合，另两项权重依次对应显式透射率损失和受光损失。</p>
{table(['方法','轮数','初始学习率','正则','权重 T / 受光','上限','中位数','P95','P99','最大值','≥ 0.55h','≥ 1h','接近上限'],spec)}</section>
<section><h2>独立短射线验证</h2>
<p>{test['valid']:,} 条有效射线用于透射率误差，网格平均 T 为 {test['stats']['original']['mesh_transmission']:.6f}。
前半、后半及整段按 1∶1∶2 合成加权 Brier 分数。{test['outside']:,} 条初始场满足起点 μ &gt; 5σ 的射线用于首碰受光。
去均值指每条射线减去 {test['probes']} 个方向上的平均响应。两种受光指标都仍受命中概率影响。</p>
{table(['方法','整段 T','加权 Brier',f"{test['probes']} 方向 MSE",'去均值 MSE','太阳方向 MSE','条件 C MSE','低命中率占比'],ray)}
<p>最后两列仅使用其中网格命中的 {test['mesh_hits']:,} 条射线。先将 {test['pairs']} 组噪声对的受光矩与进入概率分别平均，再取比值估计 C。
条件 C 的均方误差包含有限样本波动。估计概率不足 0.02 的射线仍计入统计，完全缺失时将响应记为零。最后一列给出这部分低概率射线的比例。</p>
<h2>短射线配对误差变化</h2><p>负值代表改善。± 表示按生成节点分组的一个标准误，未包含模型重新训练的随机性。</p>
{table(['比较','加权 Brier','32 方向 MSE','条件 C MSE'],paired)}
<p>短射线测试使用离散穿越代理。单场景、有限训练预算下观测到的误差无法给出所有高斯过程的表达能力上界。</p></section>
<script>
const imgs={json.dumps(list(figures.values()))};
const notes={json.dumps([n for _,n in VIEWS])};
function show(i){{
document.querySelectorAll('img').forEach((el,k)=>el.src=imgs[k][i]);
document.querySelectorAll('button').forEach((el,k)=>el.setAttribute('aria-pressed',String(i===k)));
document.getElementById('note').textContent=notes[i];
}}
show(0);
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=REFERENCES.parent/'normal-limit-196')
    args = parser.parse_args()
    result,figures = collect(args.work)
    html = document(result,figures)
    (args.work/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    (args.work/'report.html').write_text(html,encoding='utf-8')
    if result['skipped']:
        print('Missing captures:', *result['skipped'])
    for name,r in result['images'].items():
        print(name, f"T MAE={r['coverage_mae']:.6f} C={r['sun_given_hit']:.6f} ny={r['mean_normal_y']:.6f} "
              f"pC MAE={r['hit_cosine_mae']:.6f} replace p={r['mesh_p_mae']:.6f} RGB MAE={r['rgb']['mae']:.6f}")
    print(args.work/'report.html')


if __name__=='__main__':
    main()
