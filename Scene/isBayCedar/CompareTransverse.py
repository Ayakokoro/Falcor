"""Inspect saved 196^3 Bay Cedar render buffers using identical display transforms."""
import json
from pathlib import Path
import numpy as np
from ReportKernelPair import capture
from ReportVisibilityFit import png
from ValidateJointNormal import CHECK, KEY, REFERENCES, gpis, load_control

ROOT = REFERENCES.parent
OUT = ROOT/'transverse-196'
Y = np.array([.2126,.7152,.0722])
FIELDS = [
    ('透射率拟合',None,'original'),
    ('单核联合拟合','normal-limit','wide_joint'),
    ('双核叠加','kernel-pair','pair_joint'),
    ('共享均值双分量','mixture','shared'),
    ('完整双分量','mixture','full'),
    ('强制分离后再拟合','separation','calibrated'),
    ('去掉确定性梯度项','transverse','recenter'),
    ('叶片二阶矩','transverse','moment'),
    ('投影加权抽取主轴','transverse','projected')]
AREAS = dict(crown=[32,10,8,5],shade=[8,10,8,5],gap=[2,17,8,5])


def collect():
    shape = json.loads((CHECK/'lit.json').read_text())[KEY]
    ref = load_control(REFERENCES, KEY, 'original')
    y = ref['rgb']@Y
    assert shape['samples']==int(ref['spp'])==2048 and y.shape==(25,40)
    mask = ref['features'][...,0]>=.99
    buffers = {'mesh':('网格 PT',ref['rgb'],ref['features'])}
    for name,folder,key in FIELDS:
        if folder is None:
            t = load_control(REFERENCES, KEY, 'gpis')
            feat,spp = t['features'],int(t['spp'])
            lit = gpis(CHECK,KEY,'fitted','lit',shape)
        else:
            feat,lit,spp = capture(ROOT/(folder+'-196')/'validation'/key,shape)
        assert lit.shape==(8,25,40,3) and np.isfinite(lit).all() and spp==2048
        if key=='shared':
            other,samples,_ = capture(OUT/'validation/baseline',shape)
            np.testing.assert_array_equal(feat,other)
            np.testing.assert_array_equal(lit,samples)
        buffers[key]=(name,lit.mean(0),feat)
    base = buffers['shared'][1]
    old_error = np.abs(base-ref['rgb']).mean(-1)
    data,plots = {},{}
    for key,(name,rgb,feat) in buffers.items():
        delta = rgb-ref['rgb']
        err = np.abs(delta).mean(-1)
        lum = rgb@Y
        dif = lum-y
        mu = delta.mean((0,1))
        mse,offset,spatial = (delta**2).mean(),(mu**2).mean(),((delta-mu)**2).mean()
        np.testing.assert_allclose(mse,offset+spatial)
        local = {}
        for area,(x0,y0,w,h) in AREAS.items():
            local[area] = lum[y0:y0+h,x0:x0+w].mean()
        data[key] = dict(name=name,mae=err.mean(),mse=mse,offset=offset,spatial=spatial,
                         mean_y=lum.mean(),bias=lum.mean()/y.mean()-1,rgb=rgb.mean((0,1)).tolist(),
                         lower_fraction=float((err<old_error).mean()),local=local,
                         bright_pair=lum[19:21,5].mean(),correlation=np.corrcoef(y[mask],lum[mask])[0,1],
                         t_mae=np.abs(feat[...,0]-ref['features'][...,0]).mean())
        a = rgb.clip(min=0)
        signed = np.clip(dif[...,None]/.07,-1,1)
        plots[key]=[png((a/(1+a))**(1/2.2)),
                    png(.045+signed.clip(min=0)*[.95,.49,.16]+(-signed).clip(min=0)*[.16,.62,.95]),
                    png(.025+(err[...,None]/.05).clip(max=1)*[.98,.69,.22]),
                    png(np.repeat(1-feat[...,:1],3,axis=2))]
    old,new = data['shared'],data['moment']
    info = dict(areas=AREAS,matched_pairs=int(mask.sum()),models=data,
                offset_share=(old['offset']-new['offset'])/(old['mse']-new['mse']),
                spatial_reduction=1-new['spatial']/old['spatial'],
                rgb_mae_decrease=1-new['mae']/old['mae'])
    return info,plots


def report():
    info,plots=collect()
    m=info['models']
    (OUT/'comparison.json').write_text(json.dumps(info,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    html = TEMPLATE.replace('@META@',json.dumps(info,ensure_ascii=False)).replace('@PLOTS@',json.dumps(plots))
    (OUT/'comparison.html').write_text(html,encoding='utf8')
    for k,s in m.items():
        print(k, *[round(s[a],6) for a in ('mae','bias','correlation','bright_pair')])
    print(OUT/'comparison.html')


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>isBayCedar · 横向梯度补采样前后</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f4;color:#183832;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;margin:auto;max-width:1330px;padding:24px}
header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;color:#477066;font-size:15px}
h1{font-size:clamp(23px,3vw,35px);margin:8px 0 16px}h2{font-size:21px}header b{letter-spacing:1px}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:7px;margin-bottom:16px}
select,button{font:inherit;padding:6px 10px;color:#204239;background:#fff;border:1px solid #adc4bc;border-radius:6px;cursor:pointer}
button[aria-pressed=true]{background:#146550;color:white;border-color:#146550}
section{border-radius:10px;background:white;margin:18px 0;padding:18px;border:1px solid #d8e2df}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
figure{margin:0}figcaption{margin-bottom:8px;font-weight:650;font-size:18px}img{display:block;width:100%;image-rendering:pixelated}
.note,small{color:#4b655f}small{font-size:14px;display:block;margin:6px 0}
p{max-width:100ch}#legend{margin:16px 0 0}.wrap{overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:8px;text-align:right;border-bottom:1px solid #d9e3df}th{background:#eef4f1}td:first-child,th:first-child{text-align:left}
tr.chosen{background:#dfefe7}.cut{position:relative;overflow:hidden}.cut img+img{position:absolute;top:0;left:0}
#edge{position:absolute;inset:0 auto 0 50%;width:2px;background:white;box-shadow:0 0 0 1px #10261a50}
.duo{display:grid;grid-template-columns:1.35fr 1fr;gap:24px}.between{display:flex;justify-content:space-between;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0}
input{width:100%;accent-color:#146550}h2{margin:0 0 12px}aside{align-self:center}
@media(max-width:800px){.grid,.duo{grid-template-columns:1fr}body{padding:12px}section{padding:12px}}
</style>
<header><b>isBayCedar　/　枝叶近景</b><span>196³　·　40 × 25　·　2048 spp　·　目标处每体素 1.02 像素</span></header>
<h1>固定同一个双分量场，比较首碰后的梯度采样</h1>
<section>
<div id="modes" class="controls"><button>完整光照</button><button>亮度偏差</button><button>RGB 绝对误差</button><button>透射率</button></div>
<div class="grid" id="triplet"></div><p class="note" id="legend"></p>
</section>
<section class="duo">
<div>
<h2>拖动分界线对照任意两组</h2>
<div class="between"><select id="left" aria-label="左侧模型"></select><select id="right" aria-label="右侧模型"></select></div>
<div class="cut"><img id="imR" alt="右侧模型"><img id="imL" alt="左侧模型"><div id="edge"></div></div>
<input type="range" id="slide" min="0" max="100" step=".1" value="50" aria-label="左右图的分界线"></div>
<aside><h2>新版保留了哪些差异？</h2>
<p id="body"></p><p id="regions"></p><p class="note">坐标从左上角 (0, 0) 起算。右中与左中区域分别从 (32, 10) 和 (8, 10) 开始，各取 8 × 5 像素。亮点取 (5, 19) 和 (5, 20) 的平均值。线性 RGB 亮度权重为 0.2126、0.7152、0.0722。</p>
</aside></section>
<section><h2>历次渲染与网格 PT 的差距</h2><div class="wrap"><table><thead><tr><th>模型</th><th>RGB MAE</th><th>平均亮度</th><th>亮度偏差</th><th>树冠亮度相关系数</th><th>透射率 MAE</th></tr></thead><tbody id="rows"></tbody></table></div>
<p id="bias" class="note"></p><p class="note">旧双分量场的渲染与本次基准逐值一致。仅对该基准和新版二阶矩、投影加权及去掉确定性梯度的对照固定同一 GPIS 几何。表格中的其他历次拟合允许不同的几何参数。</p></section>
<script>
const info=@META@, plots=@PLOTS@, m=info.models, el=id=>document.getElementById(id);
const notes=['所有图使用相同曝光和显示映射 (x / (1 + x))^(1 / 2.2)，按最近邻放大。线性误差均在显示映射前计算。','相对网格 PT 的亮度差。橙色偏亮，蓝色偏暗，绝对差达到 0.07 时满色。','每像素三个线性颜色通道的平均绝对误差。黑色为零，黄色对应 0.05 及以上。','白色完全透射，黑色完全遮挡。原双分量与二阶矩补采样的透射率逐像素相同。'];
const buttons=[...document.querySelectorAll('#modes button')], pct=x=>(100*x).toFixed(1)+'%', n=x=>x.toFixed(4);
const [ref,a,b]=[m.mesh,m.shared,m.moment];
let mode=0;
function split(){
 const x=el('slide').value;
 el('edge').style.left=x+'%';el('imL').style.clipPath='inset(0 '+(100-x)+'% 0 0)';
}
function compare(){
 for(const [sel,id] of [['left','imL'],['right','imR']]){
  const k=el(sel).value;
  el(id).src=plots[k][mode];el(id).alt=m[k].name+' · '+buttons[mode].textContent;
 }
 split();
}
function show(i){
 mode=i;
 buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i)));
 el('legend').textContent=notes[i];
 el('triplet').innerHTML=['mesh','shared','moment'].map((k,j)=>'<figure><figcaption>'+['参考　网格 PT','之前　双分量原补采样','本次　叶片二阶矩'][j]+'</figcaption><img alt="'+m[k].name+'" src="'+plots[k][i]+'"><small>平均亮度 '+n(m[k].mean_y)+(j?'　RGB MAE '+m[k].mae.toFixed(5):'　参考值')+'</small></figure>').join('');
 compare();
}
for (const k in m){
 const v=m[k];for (const s of ['left','right'])el(s).add(new Option(v.name,k));
 const cols=[v.name,k==='mesh'?'—':v.mae.toFixed(5),n(v.mean_y),k==='mesh'?'—':(v.bias>0?'+':'')+pct(v.bias),k==='mesh'?'—':v.correlation.toFixed(3),k==='mesh'?'—':v.t_mae.toFixed(5)];
 el('rows').insertAdjacentHTML('beforeend','<tr class="'+(k==='moment'||k==='shared'?'chosen':'')+'">'+cols.map(c=>'<td>'+c+'</td>').join('')+'</tr>');
}
el('body').textContent='二阶矩组有 '+pct(b.lower_fraction)+' 的像素更接近 PT。全图亮度偏高的幅度从 '+pct(a.bias)+' 降至 '+pct(b.bias)+'。右中树冠平均亮度从 '+n(a.local.crown)+' 降至 '+n(b.local.crown)+'，PT 为 '+n(ref.local.crown)+'。';
el('regions').textContent='左中暗部仍偏亮，二阶矩组为 '+n(b.local.shade)+'，PT 为 '+n(ref.local.shade)+'。左下两个小亮点则偏暗，旧版、新版、PT 分别为 '+[a,b,ref].map(v=>n(v.bright_pair)).join('、')+'。';
el('bias').textContent='树冠亮度相关系数只统计网格命中率至少为 99% 的 '+info.matched_pairs+' 个像素。把线性 RGB 均方误差分成各通道均值差平方与去均值后的空间误差，整体色彩均值修正占总降幅的 '+pct(info.offset_share)+'，去均值后的空间误差本身下降 '+pct(info.spatial_reduction)+'。此分解使用 MSE，表中使用 MAE。';
el('left').value='shared';el('right').value='moment';
el('left').onchange=el('right').onchange=compare;el('slide').oninput=split;
buttons.forEach((b,i)=>b.onclick=()=>show(i));show(0);
</script></html>"""


if __name__=='__main__':
    report()
