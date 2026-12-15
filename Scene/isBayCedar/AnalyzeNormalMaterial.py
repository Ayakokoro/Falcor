"""Compare material and normal effects on Bay Cedar with fixed pixel footprints.

The first-hit decomposition is an exact identity for unshadowed Lambertian sunlight,
not for the multi-bounce images. The separate PT controls intervene on mesh BSDFs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'build/isBayCedar/normal-material'
SUN_SCALE = np.array([4.6,4.05,3.15])/np.pi


def mae(x):
    return float(np.abs(x).mean())


def condition(x):
    h = x[...,:1]
    return h, np.divide(x,h,out=np.zeros_like(x),where=h>0)


def decompose(mesh, gp):
    hm,m = condition(mesh)
    hg,g = condition(gp)
    common = np.minimum(hm,hg)
    am,ag = m[...,1:4],g[...,1:4]
    cm,cg = m[...,4:5],g[...,4:5]
    rm,rg = m[...,5:8],g[...,5:8]
    # R = E[a c | hit] = mean(a) mean(c) + covariance(a,c).
    # Use the midpoint product identity so the two possible substitution orders
    # get equal weight. Assign excess / missing coverage its own conditional color.
    components = {
        'base_color': common*(cm+cg)*.5*(ag-am),
        'normal_cosine': common*(am+ag)*.5*(cg-cm),
        'color_cosine_covariance': common*((rg-ag*cg)-(rm-am*cm)),
        'coverage': (hg-common)*rg-(hm-common)*rm,
    }
    if not np.allclose(sum(components.values()),gp[...,5:8]-mesh[...,5:8],atol=1e-8):
        raise ValueError('First-hit decomposition does not close')
    # Separately show the predicted change when the mesh's thin diffuse lobe
    # redirects a fraction of reflected flux to the opposite hemisphere.
    components['diffuse_transmission_proxy'] = -mesh[...,11:14]
    terms = {k: v*SUN_SCALE for k,v in components.items()}
    result = {k:mae(v) for k,v in terms.items()}
    result['normal_to_color'] = result['normal_cosine']/result['base_color']
    result['normal_to_color_plus_diffuse_transmission'] = result['normal_cosine']/mae(
        terms['base_color']+terms['diffuse_transmission_proxy'])
    result['shared_coverage'] = float(common.mean())
    for label, a, c in [('mesh',am,cm), ('gpis',ag,cg)]:
        result[label] = dict(conditional_albedo=((a*common).sum((0,1))/common.sum()).tolist(),
                             conditional_sun_cosine=float((c*common).sum()/common.sum()))
    return result


def load_control(out, key, label):
    with np.load(out/f'{key}-{label}.npz') as data:
        return dict(data)


def full_paths(out,key,mesh,controls):
    # The GPIS lighting runs from the LOD study used the same tent kernel. The
    # second-seed high-SPP detail study is available for 196 only.
    folder = out.parent/'visibility-lod'
    if key=='196-detail':
        folder /= 'check'
    rgb = np.load(folder/f'{key}-fitted-lit.npy').mean(0,dtype=np.float64)
    gpis_spp = json.loads((folder/'lit.json').read_text())[key]['samples']
    reference = mesh['rgb']
    stats = dict(gpis_mean=rgb.mean((0,1)).tolist(),gpis_lit_spp=gpis_spp)
    for name, data in controls.items():
        if not np.allclose(data['shifts'],mesh['shifts'],atol=2e-4):
            raise ValueError(f'Camera samples changed for {name}')
        if not np.allclose(data['features'][...,0],mesh['features'][...,0],atol=2e-5):
            raise ValueError(f'Primary geometry changed for {name}')
        x = data['rgb']
        stats[name] = dict(PT_mean=x.mean((0,1)).tolist(), mae_to_gpis=mae(rgb-x),
                           mae_to_original_pt=mae(x-reference), rgb_bias=(rgb-x).mean((0,1)).tolist())
    return stats


def make_report(out, results):
    from ReportVisibilityFit import png

    def table(head, rows):
        def tr(values, tag):
            return '<tr>'+''.join(f'<{tag}>{v}</{tag}>' for v in values)+'</tr>'
        return ('<div class="scroll"><table>'+tr(head,'th')+
                ''.join(tr(r,'td') for r in rows)+'</table></div>')

    html = """<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>isBayCedar · 材质与法线</title>
<style>
body{max-width:1340px;margin:auto;padding:3%;background:#f4f6f2;color:#17342e;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}
section{margin:16px 0;background:#fff;border:1px solid #dee7e2;border-radius:12px;padding:18px}
h1,h2,h3{margin:4px 0 10px}h2{font-size:21px}h3{font-size:16px}
p,small{color:#425c53}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:7px;text-align:right;border-bottom:1px solid #e0e8e1}th{background:#f2f6f3}td:first-child,th:first-child{text-align:left}
.grid{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr))}figure{margin:0}
img{width:100%;image-rendering:pixelated;display:block}figcaption{font-weight:600;margin:7px 0}
@media(max-width:750px){.grid{grid-template-columns:1fr}body{padding:12px}}
</style><small>FALCOR &nbsp; / &nbsp; LATTICE GPIS</small><h1>树冠的亮度差来自哪里？</h1>
<p>同一体素约对应一个像素。所有视角采用帐篷滤波，比较拟合后的 GPIS 和三角网格。第一组在无阴影的方向光下分离因素，第二组切换网格材质并重新追踪完整路径。</p>
<section><h2>首碰直射光的差异</h2>
<p>使用场景原太阳方向和辐照度，统一采用 Lambert 反射，移除阴影、天空和多次反弹。对每个像素，把双方共同的命中概率乘以基础色与受光余弦的条件统计量。下表是逐项取绝对值后的线性 RGB 均值，单位相同。各项可能互相抵消，不能相加当成误差占比。</p>"""
    labels = {'196-detail':'196³ 近景','385-detail':'385³ 近景','385-whole':'385³ 全景'}
    rows, controls, cosine = [], [], []
    for key, title in labels.items():
        row = results[key]
        v = row['unshadowed']
        rows.append([title, row['first_hit_spp'], *(f'{v[k]:.5f}' for k in
            ('base_color','normal_cosine','color_cosine_covariance','coverage','diffuse_transmission_proxy')),
            f"{v['normal_to_color']:.1f}×"])
        cosine.append([title,*[f"{v[k]['conditional_albedo'][1]:.4f}" for k in ('mesh','gpis')],
                       *[f"{v[k]['conditional_sun_cosine']:.4f}" for k in ('mesh','gpis')]])
        a=row['full']
        controls.append([title, a['gpis_lit_spp'],*[f"{a[k]['mae_to_gpis']:.5f}" for k in
            ('original','opaque','zeroF0')],*[f"{a[k]['mae_to_original_pt']:.5f}" for k in ('opaque','zeroF0')]])
    html+=table(['案例','样本数','基础色','法线余弦','颜色与余弦协方差','覆盖率','透射附加估计','法线 / 基础色'],rows)
    html+="""<p>记 a 为反照率，c = max(0, n · l)。在命中条件下，E[ac] = E[a] E[c] + Cov(a,c)。基础色项用两种方法的平均余弦乘反照率差，法线项用两者的平均反照率乘余弦差。剩余覆盖概率乘以各自的条件响应。透射列另行估算叶片 22% 漫透射对前后半球响应的改变，不含高光。</p>"""
    html+=table(['案例','网格绿色反照率','GPIS 绿色反照率','网格受光余弦','GPIS 受光余弦'],cosine)
    html+="""</section><section><h2>完整路径的材质对照</h2>
<p>网格原始设置、关闭薄叶漫透射、再将树皮和叶片的折射率设为 1，保持相机和网格不动。第三组把介电法向反射率 F₀ 设为零，仍使用 Falcor 的 StandardMaterial。各组采用相同的相机采样并验证了首碰覆盖率。前 3 个误差列与同一张 GPIS 光照图比较，最后两列只比较 PT 图像。</p>"""
    html+=table(['案例','GPIS 光照 spp','原版 MAE','关透射 MAE','再设 F₀=0 MAE','关透射与原版','F₀=0 组与原版'],controls)
    html+="""<p>完整路径还包含命中深度、阴影、后续反弹、材质与法线的交互以及采样噪声。改变参考材质后误差变小，仅说明原材质差异能解释部分偏差。剩余误差不能全部归因于法线。</p></section>"""
    for key,title in labels.items():
        mx=load_control(out,key,'original')['features']
        gx=load_control(out,key,'gpis')['features']
        h,m=condition(mx)
        j,g=condition(gx)
        common=np.minimum(h,j)
        maps=[
            ('网格 · 受光余弦',np.repeat(h*m[...,4:5],3,axis=-1)),
            ('GPIS · 受光余弦',np.repeat(j*g[...,4:5],3,axis=-1)),
            ('共同覆盖率',np.repeat(common,3,axis=-1))]
        maps.extend([('基础色项',common*(g[...,1:4]-m[...,1:4])*.5*(g[...,4:5]+m[...,4:5])),
                     ('法线项',common*(g[...,4:5]-m[...,4:5])*.5*(g[...,1:4]+m[...,1:4])),
                     ('叶片透射附加估计',-mx[...,11:14])])
        html+=f'<section><h2>{title}</h2><div class="grid">'
        for i,(name,image) in enumerate(maps):
            if i>=3:
                image=.03+np.abs(image*SUN_SCALE).mean(-1,keepdims=True)*np.array([15.,9.,2.])
            html+=f'<figure><figcaption>{name}</figcaption><img alt="{name}" src="{png(image)}"></figure>'
        html+='</div><small>灰度按覆盖率加权，彩色三图显示各项平均绝对值，采用同一颜色尺度。亮色表示差异较大。</small></section>'
    (out/'report.html').write_text(html+'</html>',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    out = parser.parse_args().out
    results={}
    for key in ('196-detail','385-detail','385-whole'):
        print(key)
        mesh=load_control(out,key,'original')
        gp=load_control(out,key,'gpis')
        controls={'original':mesh}
        for k in ['opaque','zeroF0']:
            controls[k]=load_control(out,key,k)
        dir_stats = decompose(mesh['features'],gp['features'])
        pt_stats = full_paths(out,key,mesh,controls)
        results[key]=dict(first_hit_spp=int(mesh['spp']), unshadowed=dir_stats, full=pt_stats)
        print('unshadowed', {k:round(v,6) for k,v in dir_stats.items() if isinstance(v,float)})
        print('mesh and GPIS', dir_stats['mesh'],dir_stats['gpis'])
        print('PT MAE', [(k,round(pt_stats[k]['mae_to_gpis'],6)) for k in controls])
    (out/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    make_report(out, results)


if __name__=='__main__':
    main()
