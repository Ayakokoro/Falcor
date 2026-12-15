"""Compare a 196^3 candidate VDB with the saved 2048 spp triangle and visibility fits.

Use Falcor's Release Python environment to render. With --report-only, replay an
existing capture using only NumPy. All comparisons use the 40 x 25 detail view.
"""
import argparse
import base64
import json
from pathlib import Path
import re

import numpy as np

from AnalyzeNormalMaterial import OUT as REFERENCES, decompose, load_control, mae
from AnalyzeVisibilityLOD import compare, gpis
from ReportVisibilityFit import png, table


CHECK = REFERENCES.parent / 'visibility-lod/check'
KEY = '196-detail'


def render(out, model, spp, config, histogram=None):
    import falcor as f
    from RenderGPIS import CAMERA, HERE, cedar_graph
    from RenderNormalMaterial import features, read
    from RenderVisibilityLOD import SEED, capture_gpis, configure

    seed = SEED + 98765  # Same start as both archived 2048 spp GPIS runs.
    app = f.Testbed(width=640, height=400, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(CAMERA)
    info = configure(app, json.loads((HERE / 'geometry/model.json').read_text(encoding='utf-8')), 196, 'detail', 0)
    if any(not np.allclose(value, config[k]) for k, value in info.items()):
        raise ValueError('Candidate camera differs from the mesh reference')
    h, w = info['height'], info['width']
    graph = cedar_graph(app.create_render_graph('JointGuides'), model, primary=True)
    graph.mark_output('GPIS.normalDepth')
    graph.mark_output('GPIS.color')
    app.render_graph = graph
    graph.get_pass('GPIS').set_properties(dict(seed=seed))
    sums = np.zeros((h, w, 15), np.float64)
    if histogram:
        from NormalHistogram import NormalHistogram
        hist = NormalHistogram()
    for i in range(spp):
        app.frame()
        rgba = read(graph, 'GPIS.color', h, w)
        guide = read(graph, 'GPIS.normalDepth', h, w)
        hit = rgba[..., 3] > 0.
        if not np.array_equal(hit, guide[..., 3] >= 0.):
            raise ValueError('Albedo and normal masks differ')
        if not np.allclose((guide[..., :3][hit]**2).sum(-1), 1., atol=.003):
            raise ValueError('Invalid primary normal')
        sums += features(hit, guide[..., :3], rgba[..., :3])
        if histogram:
            hist.add_gpis(hit,guide[..., :3])
        if i == 0 or (i+1) % 512 == 0:
            print('guides', i+1, 'coverage', sums[..., 0].mean()/(i+1), flush=True)
    np.savez(out/'primary.npz', features=sums/spp, spp=spp)
    if histogram:
        hist.save(histogram)

    graph = cedar_graph(app.create_render_graph('JointLit'), model)
    graph.mark_output('Accumulate.output')
    app.render_graph = graph
    capture_gpis(app, graph, info, model, 'lit', spp, out/'lit', seed)
    (out/'capture.json').write_text(json.dumps(dict(model=str(model), seed=seed, spp=spp, camera=info),
                                               indent=2), encoding='utf-8')


def evaluate(feat, batches, mesh):
    ref = mesh['features']
    if feat.shape != ref.shape or batches.shape != (8, *mesh['rgb'].shape):
        raise ValueError('Unexpected capture size')
    if not np.isfinite(feat).all() or not np.isfinite(batches).all() or not 0 < feat[..., 0].mean() < 1:
        raise ValueError('Invalid capture')
    return dict(coverage=float(feat[..., 0].mean()), coverage_mae=mae(feat[..., 0]-ref[..., 0]),
                sun_given_hit=float(feat[..., 4].sum()/feat[..., 0].sum()),
                hit_cosine_mae=mae(feat[..., 4]-ref[..., 4]),
                hit_normal_mae=mae(feat[..., 8:11]-ref[..., 8:11]),
                unshadowed=decompose(ref, feat), rgb=compare(batches, mesh['rgb']),
                rgb_mean=batches.mean((0, 1, 2)).tolist())


def paired_rgb_se(a, b, ref):
    # Delete matching GPIS blocks. The archived PT estimate is held fixed.
    def leave_one_out(x):
        return np.abs((x.sum(0)-x)/(len(x)-1)-ref).mean(axis=(1, 2, 3))
    return float(np.std(leave_one_out(b)-leave_one_out(a))*np.sqrt(len(a)-1))


def plate(images):
    """Annotate the PNG without requiring an imaging package or installed fonts."""
    glyphs = {
        ' ': [0]*7, 'B': [30,17,17,30,17,17,30], 'C': [14,17,16,16,16,17,14],
        'E': [31,16,16,30,16,16,31], 'F': [31,16,16,30,16,16,16],
        'G': [14,17,16,23,17,17,14], 'H': [17,17,17,31,17,17,17],
        'I': [14,4,4,4,4,4,14], 'M': [17,27,21,21,17,17,17],
        'O': [14,17,17,17,17,17,14], 'P': [30,17,17,30,16,16,16],
        'R': [30,17,17,30,20,18,17], 'S': [15,16,16,14,1,1,30],
        'T': [31,4,4,4,4,4,4],
    }
    canvas = np.full((693, 1140, 3), [.95, .97, .96])

    def label(x, y, title):
        for i, char in enumerate(title):
            mask = np.array(glyphs[char])[:, None] & (1 << np.arange(4, -1, -1))
            u = x + 18*i
            canvas[y:y+21, u:u+15][mask.repeat(3, 0).repeat(3, 1) > 0] = [.06, .21, .17]
    for j, title in enumerate(('MESH PT', 'T FIT', 'TEST')):
        x = 120 + j*340
        label(x, 16, title)
        feat, rgb = images[j]
        y = np.maximum(rgb, 0.)
        for i, img in enumerate(((y/(1+y))**(1/2.2), 1-feat[..., :1], feat[..., 4:5])):
            row = 52 + i*214
            canvas[row:row+200, x:x+320] = img.repeat(8, 0).repeat(8, 1)
    for i, title in enumerate(('RGB', 'T', 'H COS')):
        label(15, 140+i*214, title)
    return png(canvas)


def report(out, name, config):
    mesh = load_control(REFERENCES, KEY, 'original')
    vis = load_control(REFERENCES, KEY, 'gpis')
    base = gpis(CHECK, KEY, 'fitted', 'lit', config)
    if not int(mesh['spp']) == int(vis['spp']) == config['samples'] == 2048:
        raise ValueError('Need the 2048 spp reference captures')
    capture = json.loads((out/'capture.json').read_text(encoding='utf-8'))
    with np.load(out/'primary.npz') as file:
        feat = file['features']
        if int(file['spp']) != capture['spp']:
            raise ValueError('Inconsistent candidate sample counts')
    lit = np.load(out/'lit.npy').astype(np.float64)
    a, b = evaluate(vis['features'], base, mesh), evaluate(feat, lit, mesh)
    delta = b['rgb']['mae'] - a['rgb']['mae']
    se = paired_rgb_se(base, lit, mesh['rgb']) if capture['spp'] == 2048 else None
    ref = mesh['features']
    r = dict(spp=int(mesh['spp']), coverage=float(ref[..., 0].mean()),
             sun_given_hit=float(ref[..., 4].sum()/ref[..., 0].sum()),
             rgb_mean=mesh['rgb'].mean((0, 1)).tolist())
    stats = dict(name=name, capture=capture, mesh=r, visibility=a, candidate=b,
                 rgb_mae_change=delta, rgb_mae_change_jackknife_se=se)
    (out/'metrics.json').write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
    images = [(ref, mesh['rgb']), (vis['features'], base.mean(0)), (feat, lit.mean(0))]
    image = plate(images)
    (out/'compare.png').write_bytes(base64.b64decode(image.split(',')[1]))

    rows = [['网格 PT', 2048, f"{1-r['coverage']:.5f}", '—', f"{r['sun_given_hit']:.5f}", *['—']*4]]
    for label, spp, s in [('仅透射率', 2048, a), (name, capture['spp'], b)]:
        row = [label, spp, *(f'{v:.6f}' for v in (
            1-s['coverage'], s['coverage_mae'], s['sun_given_hit'], s['hit_cosine_mae'],
            s['hit_normal_mae'], s['unshadowed']['normal_cosine'], s['rgb']['mae']))]
        print(*row, flush=True)
        rows.append(row)
    metrics = table(['方法','spp','平均 T','T MAE','命中后余弦','H·cos MAE','H·n MAE','法线项','RGB MAE'], rows)
    note = (f'线性 RGB MAE 的变化为 {delta:+.6f}，按 8 组配对样本估计的刀切法标准误为 {se:.6f}。'
            '估计时固定网格参考，仅衡量 GPIS 渲染的采样波动。' if se is not None else
            '测试与基准的样本数不同，误差还受到采样噪声差异的影响。')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · {name}</title><style>
body{{max-width:1140px;margin:auto;padding:2%;background:#f2f7f5;color:#10362b;font:16px/1.7 system-ui,sans-serif}}
img{{display:block;width:100%}}.scroll{{overflow:auto}}table{{width:100%;font-variant-numeric:tabular-nums;
white-space:nowrap;border-collapse:collapse}}td,th{{padding:8px;text-align:right;border-bottom:1px solid #bbcdc6}}
td:first-child,th:first-child{{text-align:left}}th{{background:#e3eee9}}</style>
<h1>树冠近景的透射率和首碰法线</h1>
<p>196³ 网格，40 × 25 像素。三列依次为三角网格参考、仅拟合透射率的基准和本次测试 {name}。
第一行显示完整光照，统一映射为 (x / (1 + x))<sup>1/2.2</sup>。
第二行是透射率 T，第三行是首碰受光响应 E[H·cos]。后两行使用相同的线性灰度。</p>
<img src="{image}" alt="网格参考、透射率拟合和 {name} 的完整光照、透射率及首碰受光响应">
{metrics}<p>{note}</p>
<p>H 表示命中，n 为朝向相机的首碰法线，cos = max(0, n · 太阳方向)，T = 1 − E[H]。
命中后余弦按全图命中次数加权。H·cos 与 H·n 两列对逐像素期望求误差，后者按分量平均。
法线项是共同覆盖率下，无阴影 Lambert 直射中余弦差贡献的绝对值均值。
完整光照的误差在线性 RGB 上计算，还包含遮挡、材质及后续反射等影响。</p></html>"""
    (out/'report.html').write_text(html, encoding='utf-8')
    print(note, out/'report.html', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=REFERENCES.parent/'joint-normal-196')
    parser.add_argument('--model', type=Path, help='196^3 VDB to test, required for rendering')
    parser.add_argument('--name', required=True, help='Experiment identifier')
    parser.add_argument('--spp', type=int, default=2048)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--histogram',action='store_true',help='Save the distribution of first-hit normals')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9_.-]*', args.name):
        parser.error('Use letters, digits, underscores, dashes and interior dots for --name')
    out = args.work/'validation'/args.name
    config = json.loads((CHECK/'lit.json').read_text(encoding='utf-8'))[KEY]
    if not args.report_only:
        if not args.model or args.spp <= 0 or args.spp % 8:
            parser.error('Provide --model and a positive multiple of 8 for --spp')
        out.mkdir(parents=True, exist_ok=True)
        render(out, args.model.resolve(strict=True), args.spp, config,
               args.work/'hist'/(args.name+'.npz') if args.histogram else None)
    report(out, args.name, config)


if __name__ == '__main__':
    main()
