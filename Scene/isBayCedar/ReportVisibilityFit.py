"""Generate a portable, offline comparison of fitted and area-based Bay Cedar GPIS renders."""
import argparse
import base64
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from BakeVisibilityFit import DEFAULT, STEPS


FIT = 'cedar-fit-385'
VIEWS = {'whole': ('全景',''), 'detail': ('枝叶近景','-detail')}


def png(pixels):
    """Encode the numerical plot without relying on external HTML assets."""
    pixels = np.uint8(np.clip(pixels,0,1)*255+.5)
    h,w,c = pixels.shape
    assert c==3

    def chunk(t, data):
        return struct.pack('>I',len(data))+t+data+struct.pack('>I',zlib.crc32(t+data))
    body = b''.join(b'\x00'+row.tobytes() for row in pixels)
    encoded = (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+
               chunk(b'IDAT', zlib.compress(body))+chunk(b'IEND', b''))
    return 'data:image/png;base64,'+base64.b64encode(encoded).decode()


def table(head, rows):
    def row(vals, tag):
        return '<tr>'+''.join(f'<{tag}>{v}</{tag}>' for v in vals)+'</tr>'
    return '<div class="scroll"><table>'+row(head,'th')+''.join(row(v,'td') for v in rows)+'</table></div>'


def create(out):
    fit, masks, lit = [json.loads((out/f).read_text()) for f in (
        'full/fit.json','coverage/metrics.json','lit/metrics.json')]
    selection = fit['selected']
    rows, steps, figures = [],[],[]
    for view,(label,suffix) in VIEWS.items():
        ref = np.load(DEFAULT/f'cedar-mesh{suffix}.coverage.npy')
        gt = np.load(DEFAULT/f'cedar-pt-1920{suffix}.npy').reshape(400,3,640,3,3).mean((1,3))
        a, b = (masks['views'][view][k] for k in ('prior',FIT))
        rows.append([label,f'{ref.mean():.3%}',f'{a["coverage"]:.3%}',f'{b["coverage"]:.3%}',
                     f'{a["coverage_mae"]:.4f}',f'{b["coverage_mae"]:.4f}',
                     f'{1-b["coverage_mae"]/a["coverage_mae"]:.1%}'])
        def load(k, coverage):
            return np.load(out/('coverage' if coverage else 'lit')/
                           (f'{k}-{view}'+('.coverage' if coverage else '')+'.npy'))
        header = f'<h2>{label}</h2>'
        for kind in ('lit','coverage','error'):
            cols = []
            for k,name in [('mesh','三角网格'),('prior','原始 GPIS'),(FIT,'拟合后 GPIS')]:
                if kind=='lit':
                    # Apply the same display map to each linear average, including the area-reduced PT.
                    rgb = gt if k=='mesh' else load(k,False)
                    positive = np.maximum(rgb,0)
                    display = (positive/(1.+positive))**(1/2.2)
                    mae = np.abs(rgb-gt).mean()
                    if k!='mesh':
                        assert np.isclose(mae,lit['views'][view][k]['linear_rgb_mae'])
                    desc = 'PT 参考' if k=='mesh' else f'线性 RGB MAE {mae:.5f}'
                else:
                    p = ref if k=='mesh' else load(k,True)
                    mae = np.abs(p-ref).mean()
                    if k!='mesh':
                        assert np.isclose(mae,masks['views'][view][k]['coverage_mae'])
                    if kind=='error' and k!='mesh':
                        e = np.clip((p-ref)*2., -1,1)[...,None]
                        display = .04+np.maximum(e,0)*[.1,.6,.95]+np.maximum(-e,0)*[.95,.39,.06]
                        desc = f'覆盖率 MAE {mae:.5f}'
                    else:
                        display = np.repeat(p[...,None],3,axis=-1)
                        desc = f'平均覆盖率 {p.mean():.3%}'
                cols.append(f'<figure><figcaption>{name}</figcaption><img src="{png(display)}"><small>{desc}</small></figure>')
            header+=f'<div class="photos {kind}">'+''.join(cols)+'</div>'
        figures.append(header)

    for k,ratio in [('prior','原始 · 0.50'),('pooled','分组 · 0.50'),*sorted(STEPS.items(),key=lambda x:x[1])]:
        row = [f'逐节点 · {ratio:.2f}' if isinstance(ratio,float) else ratio]
        for v in VIEWS:
            item=masks['views'][v][k]
            row.extend([f'{item["coverage"]:.3%}',f'{item["coverage_mae"]:.5f}',f'{item["coverage_rmse"]:.5f}'])
        steps.append(row)

    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>isBayCedar · GPIS 几何拟合</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f2;color:#143d33;margin:auto;max-width:1480px;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;padding:3%}
h1{font-size:clamp(24px,3.3vw,40px);letter-spacing:-.04em;margin:.1em 0}h2{font-size:20px;margin:16px 0 8px}
p,small{color:#446058}section{background:#fff;border:1px solid #d7e2de;padding:18px;border-radius:12px;margin-top:18px}
.scroll{overflow:auto}table{width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}
th,td{text-align:right;padding:7px 11px;border-bottom:1px solid #e5edea}th:first-child,td:first-child{text-align:left}th{background:#eff5f2}
figure{margin:0}figcaption{font-weight:600}img{display:block;width:100%;height:auto;margin:.4em 0;border-radius:5px}
.photos{display:none;grid-template-columns:repeat(3,1fr);gap:14px}
#lit:checked~.lit,#coverage:checked~.coverage,#error:checked~.error{display:grid}
input{accent-color:#17624f}label{display:inline-block;padding:4px 12px 4px 2px;cursor:pointer}
@media(max-width:780px){.photos{grid-template-columns:1fr}section{padding:12px}}
</style><small>FALCOR &nbsp; / &nbsp; LATTICE GPIS &nbsp; / &nbsp; 385³</small><h1>isBayCedar 的树冠几何拟合</h1>
<p>随机短射线提供网格透射标签。拟合树冠的均值和振幅，保留相关长度、已解析木质节点、空气与原材质。验证相机与图像不参与拟合。</p>
<section><input id="lit" type="radio" name="mode" checked><label for="lit">光照</label>
<input id="coverage" type="radio" name="mode"><label for="coverage">首碰覆盖率</label>
<input id="error" type="radio" name="mode"><label for="error">覆盖率偏差</label>"""
    html+=''.join(figures)
    html+=f"""<p>640 × 400，Δ = 0.5 ℓmin。覆盖率为 {masks['samples']} spp，误差图蓝色代表覆盖过多，橙色代表覆盖不足，±0.5 饱和。
光照为 {lit['samples']} spp，PT 参考为 1920 × 1200 下的 1024 spp，先在线性空间按 3 × 3 平均。三幅光照图统一用 (x / (1 + x))^(1/2.2) 显示。</p></section>
<section><h2>逐像素误差和整体覆盖率</h2>"""
    html+=table(['视角','网格覆盖率','原覆盖率','拟合覆盖率','原 MAE','拟合 MAE','MAE 降幅'],rows)
    html+='<h2>跨格距对比</h2>'
    html+=table(['方法 · Δ / ℓmin','全景覆盖率','全景 MAE','全景 RMSE','近景覆盖率','近景 MAE','近景 RMSE'],steps)
    html+='<p>各项误差均与三角网格参考比较。逐节点组只更改格距，沿用同一个拟合结果。GPIS 与网格参考的像素滤波、地面处理有差异。覆盖率误差含有限采样噪声。</p></section>'
    html+=f"""<section><h2>训练与留出短射线</h2>
<p>以 {fit['nodes']:,} 个树冠节点为中心，每个节点生成 {fit['chords_per_node']} 条长 8 个体素的随机弦。
剔除采样点受实心木质节点影响的弦。用 {fit['train']:,} 条弦训练，用 {fit['validation']:,} 条留出弦选择轮次。
前半段、后半段和整段的透射概率平方误差分别占 25%、25%、50%。拟合用 101 点离散近似，图像使用 Falcor 的分段三次求交。</p>"""
    stats=[]
    for label,k in [('初始场','prior'),('分组更新','shared'),('逐节点更新',selection)]:
        item=fit['stats'][k]
        stats.append([label,f'{item["prediction"][2]:.3%}',f'{item["target"][2]:.3%}',
                      f'{item["brier"][2]:.6f}',f'{item["weighted_score"]:.6f}'])
    html+=table(['阶段','整段预测透射率','网格透射率','整段 Brier','加权 Brier'],stats)
    html+='</section></html>'
    (out/'report.html').write_text(html,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT/'visibility-fit')
    create(parser.parse_args().out)
