"""Assemble the paired ray and camera experiments into one portable report."""
import argparse
import json
from pathlib import Path

import numpy as np

from ValidateJointNormal import REFERENCES, CHECK, KEY, load_control, paired_rgb_se
from ReportVisibilityFit import png, table


LABEL = dict(original='原透射率场',control='各向同性 · T',light='各向同性 · λ=1',
             joint='各向同性 · λ=8',tensor_t='方向核 · T',
             tensor_light='方向核 · λ=1',tensor='方向核 · λ=8')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def panel(feat, rgb, ref, truth):
    col = np.maximum(0,rgb)
    error = np.abs(rgb-truth).mean(2,keepdims=True)
    def gray(x):
        return png(np.repeat(x[...,None],3,axis=2))
    def diff(x, scale):
        a = np.clip(x[...,None]*scale,-1.,1.)
        return png(.035+np.maximum(a,0)*[.97,.44,.06]+np.maximum(-a,0)*[.03,.68,.94])
    return [png((col/(1+col))**(1/2.2)),gray(1-feat[...,0]),gray(feat[...,4]),
            gray(.5+.5*feat[...,9]),png(.035+error*[9.,5.,2.]),
            diff(ref[...,0]-feat[...,0],10),diff(feat[...,4]-ref[...,4],4)]


def create(work):
    out = work/'validation'
    test = load(work/'test.json')
    if test['canopy']!='DirectionalCanopy':
        raise ValueError('Re-run the independent test with --directional')
    mesh = load_control(REFERENCES,KEY,'original')
    ref,truth = mesh['features'],mesh['rgb']
    vis = load_control(REFERENCES,KEY,'gpis')['features']
    baseline = np.load(CHECK/f'{KEY}-fitted-lit.npy').astype(float)
    original = load(out/'control/metrics.json')
    image = {'original':original['visibility']}
    plates = dict(mesh=panel(ref,truth,ref,truth), original=panel(vis,baseline.mean(0),ref,truth))
    batches = {'original':baseline}
    for name in list(LABEL)[1:]:
        path = out/name
        v = load(path/'metrics.json')
        if v['capture']['spp'] != 2048 or v['visibility']!=image['original']:
            raise ValueError('Mismatched samples or references')
        image[name] = v['candidate']
        batches[name] = np.load(path/'lit.npy').astype(float)
        with np.load(path/'primary.npz') as data:
            plates[name] = panel(data['features'],batches[name].mean(0),ref,truth)

    m = original['mesh']
    def fmt(values):
        return [f'{v:.6f}' for v in values]
    rows = [['网格 PT', f"{1-m['coverage']:.6f}",'—',f"{m['sun_given_hit']:.6f}",'—','—','—','—']]
    chords = []
    for key,name in LABEL.items():
        x = image[key]
        rows.append([name]+fmt([1-x['coverage'],x['coverage_mae'],x['sun_given_hit'],
            x['hit_cosine_mae'],x['hit_normal_mae'],x['unshadowed']['normal_cosine'],x['rgb']['mae']]))
        s = test['stats'][key]
        chords.append([name]+fmt([s[k] for k in
                     ('transmission','weighted_score','lambert_mse','centered_mse','sun_mse')]))
    delta = []
    pairs = [('control','light'),('control','joint'),('tensor_t','tensor_light'),
             ('tensor_t','tensor'),('original','tensor')]
    relative = {}
    for a,b in pairs:
        stats = test['paired'][a][b]
        change = image[b]['rgb']['mae']-image[a]['rgb']['mae']
        se = paired_rgb_se(batches[a],batches[b],truth)
        relative[b+'-'+a] = dict(rgb_delta=change,rgb_se=se)
        def pm(k):
            return f"{stats[k]['delta']:+.6f} ± {stats[k]['se']:.6f}"
        delta.append([LABEL[b]+' 减 '+LABEL[a],pm('weighted_score'),pm('lambert_mse'),
                      f'{change:+.6f} ± {se:.6f}'])
    (work/'metrics.json').write_text(json.dumps(dict(mesh=m,images=image,relative=relative,rays=test),
                                               indent=2,allow_nan=False),encoding='utf-8')
    columns = ''.join(f'<figure><figcaption>{title}</figcaption><img id="{key}" src="{plates[key][0]}" alt="{title}"></figure>'
                      for key,title in [('mesh','三角网格 PT'),*LABEL.items()])
    choices = ['完整光照','透射率 T','首碰受光响应','法线 Y 分量','RGB 绝对误差','透射率偏差','受光响应偏差']
    buttons = ''.join(f'<button onclick="show({i})" aria-pressed="{"true" if i==0 else "false"}">{name}</button>'
                      for i,name in enumerate(choices))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · 透射率与首碰法线</title>
<style>
body{{max-width:1280px;margin:auto;padding:3%;background:#f3f5ef;color:#17352f;font:16px/1.65 system-ui,sans-serif}}
section{{background:white;padding:20px;border:1px solid #d8e2dc;border-radius:14px;margin:18px 0}}
h1,h2,figure{{margin:0}}h2{{font-size:21px}}p,small{{color:#465e58}}
.photos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr));gap:16px}}
img{{width:100%;image-rendering:pixelated}}figcaption{{font-weight:600;margin:8px 0}}
button{{border:1px solid #bfd4cb;background:white;color:#124437;font:inherit;padding:5px 10px;margin:4px;cursor:pointer;border-radius:6px}}
button[aria-pressed=true]{{background:#09584d;color:white}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{border-bottom:1px solid #dce6e0;padding:8px;text-align:right}}td:first-child,th:first-child{{text-align:left}}
.scroll{{overflow:auto}}th{{background:#e9f2ed}}tr:hover{{background:#f4f8ec}}
</style>
<h1>isBayCedar · 透射率和首碰法线联合拟合</h1>
<p>196³ 体素节点，40 × 25 像素近景，2048 spp。原透射率场作为起点，其余各组各训练三轮。
T 组只优化透射率，λ 表示附加的多方向首碰受光损失权重。材质、格距和渲染求交器保持不变。</p>
<section>{buttons}<div class="photos">{columns}</div>
<small id="note"></small></section>
<section><h2>近景相机验证</h2><p>H 是首碰指示量，c = max(0, n · 太阳方向)。
命中后余弦按图中命中次数加权。其余误差是相对网格参考的平均绝对误差。
法线项仅衡量共同覆盖区域内无阴影 Lambert 直射中余弦引起的差异。</p>
{table(['方法','平均 T','T MAE','命中后余弦','E[Hc] MAE','E[Hn] MAE','法线项','线性 RGB MAE'],rows)}</section>
<section><h2>独立短射线验证</h2>
<p>透射率使用 {test['valid']:,} 条有效短射线，网格整段平均 T 为 {test['stats']['original']['mesh_transmission']:.6f}。
加权 Brier 分数按前半、后半、整段的 1∶1∶2 合成。首碰指标使用其中起点满足初始 μ &gt; 5σ 的 {test['outside']:,} 条。
训练用 12 个光照方向，测试用另外 32 个方向和场景太阳方向。去均值一列逐条射线减去方向均值，仍包含命中概率。</p>
{table(['方法','整段平均 T','加权 Brier','32 方向 MSE','去均值 MSE','太阳方向 MSE'],chords)}
<p>所有组共用相同的有限格点噪声和随机数。训练与短射线测试使用离散生存概率以及局部三次根近似。
相机验证使用 Falcor 原有的连续分段三次求交路径。</p></section>
<section><h2>配对差异</h2><p>负值表示误差下降。± 后给出一个标准误。
短射线按生成节点分组，图像按 8 组 GPIS 样本作配对刀切估计，网格参考固定。这里没有估计训练随机性或跨场景波动。</p>
{table(['对照','加权 Brier 变化','32 方向 MSE 变化','线性 RGB MAE 变化'],delta)}</section>
<script>
const images={json.dumps(plates)};
const notes=['所有图采用相同的显示映射。原始渲染为 40 × 25，这里用最近邻放大。','线性灰度，白色对应完全透射。','线性灰度，显示 E[Hc]。','显示 0.5 + 0.5 E[H nᵧ]，深色表示向下。','逐像素线性 RGB 绝对误差取通道均值，颜色越亮误差越大。','橙色偏高，青色偏低。偏差绝对值 0.1 达到满色。','橙色偏高，青色偏低。偏差绝对值 0.25 达到满色。'];
function show(i) {{
 for (const [id,vals] of Object.entries(images)) document.getElementById(id).src=vals[i];
 document.querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
 document.getElementById('note').textContent=notes[i];
}}
show(0);
</script></html>"""
    (work/'report.html').write_text(html,encoding='utf-8')
    for row in rows+chords+delta:
        print(*row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=REFERENCES.parent/'joint-normal-196')
    create(p.parse_args().work)
