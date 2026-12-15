"""Make the offline report from matched PT, Falcor and analytic chord captures."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from AnalyzeVisibilityLOD import compare, reference, visual
from RenderFourWay import OUT, REF, AXES, BASE
from ReportVisibilityFit import png, table


NAMES = {'mesh':'网格 PT','A':'A · 标量消光','B':'B · 方向进入率','C':'C · GP ＋ 叶片法线',
         'D':'D · GP 原始梯度','C0':'C₀ · 单核 ＋ 叶片法线','D0':'D₀ · 单核原始梯度'}
VIEWS = {'whole':'全景','detail':'枝叶近景'}
Y = np.array([.2126,.7152,.0722])


def paired(a,b,ref):
    # Conditional on the fixed, finite-spp PT reference. Delete one batch
    # simultaneously across both methods since the camera seeds are shared.
    def loss(x):
        delta = x.mean(0)-ref
        return np.array([np.abs(delta).mean(),(delta**2).mean()-x.var(0,ddof=1).mean()/len(x)])
    n = len(a)
    omit = [loss(np.delete(a,k,0))-loss(np.delete(b,k,0)) for k in range(n)]
    se = np.std(omit,axis=0)*np.sqrt(n-1.)
    return {name:dict(delta=float(d),se=float(s))
            for name,d,s in zip(('mae','mse_noise_corrected'),loss(a)-loss(b),se)}


def collect(work,view):
    source = REF if view=='whole' else REF/'check'
    cfg = json.loads((source/'pt.json').read_text())['196-'+view]
    ref = reference(source,'196-'+view,cfg)['tent']
    rgb,mask = ref[...,:3],ref[...,3]
    scores = dict(camera=cfg,mesh=dict(coverage=mask.mean(),luminance=(rgb@Y).mean()))
    features = None
    if view=='detail':
        with np.load(BASE/'normal-material/196-detail-original.npz') as control:
            features = control['features']
            np.testing.assert_allclose(rgb,control['rgb'],atol=1.e-6)
            np.testing.assert_allclose(mask,features[...,0],atol=1.e-6)
    plots = dict(mesh=visual(rgb,mask,ref))
    frames, image = {},dict(mesh=rgb)
    seed = None
    for name in list(NAMES)[1:]:
        folder = work/'renders'/view/name
        meta = json.loads((folder/'capture.json').read_text())
        if seed is None:
            seed = meta['options']['seed']
        assert seed==meta['options']['seed'] and cfg['samples']==meta['spp'] and name==meta['model']
        assert all(np.allclose(x,cfg[k]) for k,x in meta['camera'].items())
        assert meta['options'].get('sdfTransverseMode',0)==(0 if name in ('D','D0') else 7)
        assert ('sdfLocalRateFile' in meta['options'])==(name in ('A','B'))
        lit,cov,feat = [np.load(folder/(key+'.npy')).astype(float) for key in ('lit','coverage','features')]
        if (lit.shape!=(8,*rgb.shape) or cov.shape!=(8,*mask.shape) or not np.isfinite(lit).all()
                or not np.isfinite(feat).all() or cov.min() < -1.e-5 or cov.max()>1.00001):
            raise ValueError(f'Bad buffers for {view} {name}')
        np.testing.assert_allclose(cov.mean(0),feat[...,0],atol=1.e-6)
        frames[name] = (lit,cov)
        image[name] = lit.mean(0)
        plots[name] = visual(image[name],cov.mean(0),ref)
        scores[name] = dict(rgb=compare(lit,rgb),coverage_error=compare(cov,mask),
                            coverage=cov.mean(),luminance=(image[name]@Y).mean(),
                            primary_sha256=meta['primary_sha256'],gpu_ms=meta['lit']['median_ms'],
                            primary_ms=meta['coverage']['median_ms'])
        if features is not None:
            scores[name].update(first_cosine_mae=np.abs(feat[...,4]-features[...,4]).mean(),
                                albedo_mae=np.abs(feat[...,1:4]-features[...,1:4]).mean())
    for a,b in [('C','D'),('C0','D0')]:
        assert scores[a]['primary_sha256']==scores[b]['primary_sha256']
        np.testing.assert_array_equal(frames[a][1],frames[b][1])
    scores['paired'] = {a+'-'+b:dict(rgb=paired(frames[a][0],frames[b][0],rgb),
                                     coverage=paired(frames[a][1],frames[b][1],mask))
                        for a,b in [('B','A'),('C','B'),('C','D'),('C0','B'),('C0','D0')]}
    def strip(fields):
        row = np.concatenate([image[k] for k in fields],axis=1).clip(min=0)
        scale = 6 if view=='detail' else 1
        return ((row/(1+row))**(1/2.2)).repeat(scale,0).repeat(scale,1)
    return scores,plots,strip(['mesh',*'ABCD']),strip(['mesh','A','B','C0','D0'])


def chart(v):
    palette = {'mesh':'#172e31','A':'#ba640d','B':'#047555','C':'#7546ba','GP_VIS':'#1475c3'}
    out = ['<svg viewBox="0 0 700 258" role="img" aria-label="不同长度的平均透射率">']
    for i in range(6):
        y = 20+i*40
        out.append(f'<path d="M50 {y}h625" stroke="#dfebe7"/><text x="12" y="{y+5}">{1-i/10:.1f}</text>')
    for i in range(9):
        out.append(f'<text x="{43+78*i}" y="244">{i}h</text>')
    for key,color in palette.items():
        line = ' '.join(f'{50+625*t/8:.2f},{20+400*(1-z):.3f}' for t,z in zip(v['length_h'],v['outside'][key]['prefix_t']))
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    out.append('</svg>')
    for k,c in palette.items():
        label = dict(mesh='网格',A='A',B='B',C='C / D',GP_VIS='C₀ / D₀')[k]
        out.append(f'<b style="color:{c}">━ {label}　</b>')
    return ''.join(out)


def ray_tables(v):
    o = v['outside']
    rows = []
    for k,name in [('mesh','网格'),('A','A'),('B','B'),('C','C / D'),('GP_VIS','C₀ / D₀')]:
        m = o[k]
        rows.append([name,*[f'{m[j]:.5f}' for j in ['transmission','full_brier','cdf_brier','hit_distance_w1_h']]])
    summary = table(['模型','平均 T(8h)','整段 Brier','前缀 Brier','首碰 W₁ / h'],rows)
    rows = [[k,str(d['count']),*[f'{d[j]["full_brier"]:.5f}' for j in ('A','B','C','GP_VIS')]]
            for k,d in o['directions'].items()]
    angles = table(['方向','条数','A','B','C / D','C₀ / D₀'],rows)
    rows = []
    for key,label in [('C','连续 GP'),('independent','两个半段直接相乘'),
                      ('outside_midpoint','扣除重复中点事件'),('outside_midpoint_same_component','再固定同一分量')]:
        c = o[key]
        s = c.get('brier_minus_gp')
        rows.append([label,f'{c["transmission"]:.6f}',f'{c["full_brier"]:.7f}',
                     '—' if not s else f'{s["delta"]:+.7f} ± {s["se"]:.7f}'])
    return dict(SUMMARY=summary,ANGLES=angles,CHART=chart(v),
                JOINT=table(['8h 预测','平均 T','整段 Brier','相对连续 GP 的差 ± SE'],rows))


def report(work):
    v = json.loads((work/'visibility.json').read_text())
    assert v['outside']['count']==180885 and not v['limit'] and v['pairs']>=8
    scores,plots,rows,controls = {},{},{},{}
    for view in VIEWS:
        scores[view],plots[view],rows[view],controls[view] = collect(work,view)
    for name,panels in [('comparison',rows),('control',controls)]:
        sheet = np.concatenate((panels['whole'],np.ones((4,1200,3)),panels['detail']))
        (work/(name+'.png')).write_bytes(base64.b64decode(png(sheet).split(',')[1]))
    fit = json.loads((work/'local/fit.json').read_text())
    stats = json.loads(AXES.with_suffix('.json').read_text())
    active,observed = fit['nodes'],stats['observed']
    sizes = {}
    for k,n in [('A',1),('B',7),('C',14),('D',14),('C0',2),('D0',2)]:
        axes = 0 if k in ('D','D0') else observed*8*4
        sizes[k] = dict(node_floats=n,active_bytes=n*active*4,axis_bytes=axes,
                        parameter_mib=(n*active*4+axes)/2**20)
    scores['storage'] = sizes
    scores['local_sidecars'] = {k:(work/'local'/(k+'.bin')).stat().st_size for k in 'AB'}
    scores['axis_sidecar'] = AXES.stat().st_size
    (work/'metrics.json').write_text(json.dumps(scores,indent=2,allow_nan=False))
    html = HTML
    for tag,data in {**ray_tables(v),'PLOTS':json.dumps(plots),'SCORES':json.dumps(scores),
                     'NAMES':json.dumps(NAMES,ensure_ascii=False)}.items():
        html = html.replace('@'+tag+'@',data)
    (work/'report.html').write_text(html,encoding='utf-8')
    for view in VIEWS:
        for key in list(NAMES)[1:]:
            row = scores[view][key]
            print(view,key,*[round(x,6) for x in (row['rgb']['mae'],row['coverage_error']['mae'],row['gpu_ms'])])
    print(work/'report.html')


HTML = '''<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · 可见性和着色法线对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f3f5f4;max-width:1450px;padding:24px;color:#183433;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}
header,.group,.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center}header{justify-content:space-between;color:#286556}
h1{font-size:clamp(23px,3.5vw,36px);margin:8px 0 16px}h2{font-size:22px;margin:0 0 8px}p{margin:10px 0;color:#395756;max-width:110ch}
section{border:1px solid #dde6e2;background:white;padding:18px;margin:15px 0;border-radius:12px}
button,select{padding:6px 11px;font:inherit;color:inherit;background:white;border:1px solid #afc7bf;border-radius:6px;cursor:pointer}button.on{background:#105846;color:white}
.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:14px 0}.group{gap:6px}.controls{justify-content:space-between}
figure{margin:0}figcaption{font-weight:600;margin-bottom:5px;font-size:15px}img{display:block;width:100%;image-rendering:pixelated}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:24px;align-items:center}svg{width:100%;display:block;font-size:14px;fill:#356057}
.cut{position:relative;margin:10px 0}.cut img+img{position:absolute;top:0}#edge{position:absolute;top:0;bottom:0;width:2px;background:white;box-shadow:0 0 0 1px #10261a77}
input{width:100%;accent-color:#146550}.scroll{overflow:auto}table{font-size:15px;white-space:nowrap;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:8px;border-bottom:1px solid #e2ebe6}th{background:#eaf2ee}td:first-child,th:first-child{text-align:left}
small{font-size:14px;color:#47675d}.best{color:#067454;font-weight:bold}details{margin:12px 0}summary{cursor:pointer;font-weight:600}
@media(max-width:860px){body{padding:10px}section{padding:12px}.grid{grid-template-columns:1fr 1fr}.duo{grid-template-columns:1fr}}
</style>
<header><b>FALCOR　 / 　isBayCedar</b><span>196³　·　Δ = 0.5 ℓmin　·　约 1 体素 / 像素</span></header>
<h1>树冠可见性与首碰法线如何影响外观</h1>
<p>用同一份三角网格的路径追踪结果作参照。A、B、C 在树冠使用同一套投影加权叶片主轴。C 与 D 共用 GP realization，D 直接使用 GP 梯度着色。</p>
<section>
<div class="controls"><div class="group" id="view"><button>全景</button><button>枝叶近景</button></div>
<div class="group" id="mode"><button>完整光照</button><button>绝对误差</button><button>覆盖率</button><button>覆盖偏差</button></div>
<div class="group" id="set"><button>双分量 GP</button><button>单核对照</button></div></div>
<div class="grid" id="images"></div><small id="legend"></small></section>
<section class="duo"><div><div class="controls"><select id="left" aria-label="左图"></select><select id="right" aria-label="右图"></select></div>
<div class="cut"><img id="back"><img id="front"><span id="edge"></span></div><input id="slider" type="range" min="0" max="100" step=".1" value="50" aria-label="分界线"></div>
<div><h2 id="title"></h2><p id="diff"></p><p id="effect"></p><p>所有组共用平均反照率、漫反射、环境与方向光。C 的着色法线用于余弦和反弹方向，几何梯度仍用于后续射线的起点条件。木质节点所在单元保留原始 GP 求交和法线。</p></div></section>
<section><h2>相机测试</h2><div class="scroll"><table><thead><tr><th>方法</th><th>RGB MAE</th><th>覆盖率 MAE</th><th>平均覆盖</th><th>亮度偏差</th><th>主射线 ms</th><th>光照 ms</th><th>参数 MiB</th></tr></thead><tbody id="scores"></tbody></table></div>
<p id="noise"></p><small>MAE 使用线性空间。亮度偏差以网格平均亮度归一。时间为 RTX 4060 Laptop 单帧 1 spp 的 Falcor GPIS pass，预热后 96 帧 GPU 中位数。参数量按 298,819 个活跃树冠节点的 FP32 几何参数和 276,743 个有法线观测节点的主轴与权重计，排除索引、材质、木质和公共缓冲。A/B 的实验实现还加载 GP 木质参考，参数量不能当作实际显存。</small></section>
<section><h2>独立短射线 · 从外部出发的 180,885 条</h2>
<div class="duo"><div>@CHART@</div><div>@SUMMARY@<p>每条弦长 8h。Brier 以三角形是否遮挡为二值标签。前缀 Brier 对 100 个长度取平均。W₁ 比较命中后汇总的首碰距离分布，忽略空间配对。三种误差越小越好。</p></div></div>
<details><summary>按绝对值最大的方向分量划分，查看各方向的整段 Brier</summary>@ANGLES@</details>
<p>A 为标量消光。B 使用 Macrofacet 的局部进入率，扩展到固定振幅和方向精度矩阵。C/D 来自共享均值与振幅的双 GP，联合拟合透射率和法线。C₀/D₀ 使用只拟合透射率的各向同性单核。两种 GP 的差异同时包含核、参数数量和训练目标。</p>
<small>测试从训练外的 437,434 条有效弦中按冻结的单核初值筛选起点 μ &gt; 5σ。GP 沿用 101 点训练代理，A/B 用 0.08h 中点积分。渲染使用真实分段三次求交和逐格至多 0.25h 的中点步长。图像与短射线结果需分别解读。</small></section>
<section><h2>跨段相关性是否改善联合透射率</h2>@JOINT@
<p>将同一条弦分为两个 4h 半段。直接相乘会重复计算中点处于外部的事件。先除以 P(Fmid &gt; 0)，再让两半共用同一个 GP 分量，即可检查除此以外的跨段依赖。标准误按采样中心所属节点聚类。最后一行的差小于一个标准误，当前树冠数据未显示稳定收益。</p></section>
<script>
const plots=@PLOTS@,stats=@SCORES@,names=@NAMES@,el=id=>document.getElementById(id);
const state={view:0,mode:0,set:0},num=x=>x.toFixed(5),pct=x=>(100*x).toFixed(2)+'%';
function split(){const x=el('slider').value;el('front').style.clipPath='inset(0 '+(100-x)+'% 0 0)';el('edge').style.left=x+'%'}
function update(){
 const view=state.view?'detail':'whole',kind=['lit','lit_error','mask','coverage_error'][state.mode],r=stats[view],p=plots[view];
 const gp=state.set?['C0','D0']:['C','D'],ids=['mesh','A','B',...gp];
 const src=k=>p[k][kind];
 el('images').innerHTML=ids.map(k=>'<figure><figcaption>'+names[k]+'</figcaption><img alt="'+names[k]+'" src="'+src(k)+'"></figure>').join('');
 el('legend').textContent=['所有图使用相同显示映射与最近邻放大。','黄色越亮，逐像素 RGB 平均绝对误差越大。','白色表示完全覆盖，黑色表示未命中。','蓝色表示遮挡过多，橙色表示遮挡不足。'][state.mode];
 for(const [id,s] of [['front','left'],['back','right']]){el(id).src=src(el(s).value);el(id).alt=names[el(s).value]}split();
 const [c,d]=gp,cam=r.camera;
 el('title').textContent=(state.view?'近景':'全景')+' · '+cam.width+' × '+cam.height+' · '+cam.samples+' spp';
 el('diff').textContent='与网格比较，同用叶片法线的三组中，RGB MAE 最低的是 '+names[['A','B',c].sort((a,b)=>r[a].rgb.mae-r[b].rgb.mae)[0]]+'。';
 const change=r[c].rgb.mae/r[d].rgb.mae-1;
 el('effect').textContent='从 '+names[d]+' 换为 '+names[c]+'，RGB MAE '+(change<0?'下降':'上升')+pct(Math.abs(change))+'。逐样本掩码、深度和反照率的哈希完全一致。';
 el('scores').innerHTML=Object.keys(names).map(k=>{const x=r[k],base=k=='mesh';
 const row=[names[k],base?'—':num(x.rgb.mae),base?'—':num(x.coverage_error.mae),pct(x.coverage),base?'—':pct(x.luminance/r.mesh.luminance-1),base?'—':x.primary_ms.toFixed(3),base?'—':x.gpu_ms.toFixed(3),base?'—':stats.storage[k].parameter_mib.toFixed(2)];
 return '<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>'}).join('');
 el('noise').textContent='配对 RGB MAE 差值与标准误（固定 PT 参考，8 个批次的刀切法）　'+['B-A',c+'-B',c+'-'+d].map(key=>{const m=r.paired[key].rgb.mae;return key+'  '+num(m.delta)+' ± '+num(m.se)}).join('　');
}
for(const id of ['left','right']){const select=el(id);for(const [k,name] of Object.entries(names))select.add(new Option(name,k));select.onchange=update}
el('left').value='B';el('right').value='C';el('slider').oninput=split;
for(const id of Object.keys(state)){const group=[...el(id).children];group.forEach((b,i)=>{b.classList.toggle('on',i==0);b.onclick=()=>{state[id]=i;group.forEach((x,j)=>x.classList.toggle('on',i==j));if(id=='set')el('right').value=i?'C0':'C';update()}})}
update();
</script></html>'''


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=OUT)
    report(p.parse_args().work)
