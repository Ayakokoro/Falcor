"""Build a portable Dragon LOD comparison from metrics.json and rendered PNGs."""
import argparse
import base64
import json
from pathlib import Path


DEFAULT = Path(__file__).resolve().parents[2] / "build/TungstenGPIS/macrofacet-lod/DragonGPIS"


def encode(root, name):
    path = (root / name).resolve()
    if root not in path.parents or path.suffix.lower() != ".png":
        raise ValueError(f"Invalid preview path {name}")
    blob = path.read_bytes()
    if not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Not a PNG file: {path}")
    return base64.b64encode(blob).decode("ascii")


def payload(root):
    """Store repeated previews once, including shared Lattice reference differences."""
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    models = metrics["models"]
    if "lattice" not in models or "ggx" not in models:
        raise ValueError("A paired comparison requires Lattice and Macrofacet GGX")
    rows, images = {}, {}
    for row in metrics["rows"]:
        key = row["key"]
        case = (row["model"], row["level"], row["method"])
        if case in rows:
            raise ValueError(f"Duplicate LOD run {case}")
        rows[case] = key
        row["preview"] = {}
        for channel, suffix in (("rgb",""), ("coverage","-coverage"), ("own","-own"), ("lattice","-lattice")):
            encoded = encode(root, key + suffix + ".png")
            row["preview"][channel] = images.setdefault(encoded, len(images))
    for model in models:
        if (model, 0, "source") not in rows:
            raise ValueError(f"Missing L0 baseline for {model}")
    return json.dumps(dict(metrics=metrics, images=list(images)), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).replace("<", "\\u003c")


def report(folder=DEFAULT):
    folder = Path(folder).resolve()
    output = folder / "report.html"
    output.write_text(PAGE.replace("/*DATA*/", payload(folder)), encoding="utf-8")
    print(output)
    return output


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dragon · Macrofacet 跨 LOD 对比</title>
<style>
:root{color-scheme:dark;--bg:#0d1318;--panel:#161f26;--rule:#303d47;--sub:#b2bfc8;--fg:#f0f4f8;--accent:#a5e4d4}
*{box-sizing:border-box}
body{max-width:1440px;margin:auto;padding:28px 32px 54px;background:var(--bg);color:var(--fg);
font:14px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,nav,nav>div,figcaption,.bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header,figcaption,.bar{justify-content:space-between}
h1,h2{font-size:24px;line-height:1.4;letter-spacing:.01em;margin:0;font-weight:600}
h1 span{color:var(--accent)}h2{font-size:18px}
p{margin:9px 0}p,small,th,header small,.muted{color:var(--sub)}small{font-size:13px}
nav{border-block:1px solid var(--rule);margin:18px 0 12px;padding:12px 0;gap:10px 26px}
button{font:inherit;font-size:13px;background:var(--panel);color:var(--fg);border:1px solid #41525f;
border-radius:5px;cursor:pointer;padding:4px 11px}
button:focus-visible{outline:2px solid white;outline-offset:2px}
button:hover{border-color:var(--accent)}button[aria-pressed=true]{color:#0e201f;background:var(--accent);border-color:var(--accent)}
.bar{margin-top:25px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:10px 0}
figure{margin:0;background:var(--panel);border:1px solid var(--rule);border-radius:7px;overflow:hidden}
figcaption{padding:7px 11px;font-size:13px}.view{position:relative;overflow:hidden;background:#000}
.difference{isolation:isolate;filter:brightness(4)}.difference img+img{mix-blend-mode:difference}
img{display:block;position:absolute}svg{display:block;width:100%;height:auto}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right}
td,th{padding:6px 10px;border-bottom:1px solid var(--rule)}
th{background:var(--panel);font-weight:500}td:first-child,th:first-child{text-align:left}
tr.selected{background:#213337}tbody tr:hover{background:#273a41}
.bar .legend,#extent{display:flex;gap:7px 14px;flex-wrap:wrap;font-size:13px}
.legend span:before{content:"";display:inline-block;width:10px;height:10px;margin-right:7px;background:currentColor;border-radius:50%}
td.muted{font-size:12px}#scope{font-size:13px}.note{border-left:2px solid var(--accent);padding-left:12px}
#rows tr{cursor:pointer}.jump{padding:0;background:transparent;border:none;text-decoration:underline;text-underline-offset:3px}
summary{cursor:pointer;padding:8px 0;color:var(--fg)}details{border-bottom:1px solid var(--rule);margin-top:14px}
@media(max-width:920px){body{padding:16px}.grid{gap:6px}figcaption{padding:6px 8px}}
@media(max-width:740px){.grid{grid-template-columns:1fr}button{padding:5px 9px}nav{gap:9px}}
</style>
<header><h1>Dragon　<span>Macrofacet</span> 跨 LOD 对比</h1><small id="meta"></small></header>
<nav aria-label="对照设置">
  <div id="mode"></div><div id="model"></div><div id="method"></div>
  <div id="level"></div><div id="target"></div><div id="view"></div><div id="crop"></div>
</nav>
<div class="bar"><b id="dimensions"></b><small id="scope"></small></div>
<section class="grid" id="gallery"></section>
<p id="description"></p>
<div class="bar"><h2>跨层变化</h2><div class="legend" id="legend"></div></div>
<section class="grid" id="charts"></section>
<p id="note" class="note"></p>
<div class="bar"><h2>误差与 GPU 耗时</h2><div id="extent"></div></div>
<div class="scroll"><table>
<thead><tr><th>对照组</th><th>层级</th><th>PSNR ↑<br>dB</th><th>显示<br>MAE ↓</th><th>前景<br>MAE ↓</th><th>低频<br>MAE ↓</th><th>亮度<br>偏移</th><th>覆盖率</th><th>覆盖 MAE ↓<br>百分点</th><th>覆盖 RMSE ↓<br>校正 · 百分点</th><th>部分覆盖区 RMSE ↓<br>校正 · 百分点</th><th>低频 HDR RMSE ↓<br>校正</th><th>GPU<br>ms</th><th>加速比<br>对自身 L0</th></tr></thead>
<tbody id="rows"></tbody></table></div>
<p class="muted">点击数据行可切换层级。局部放大只改变预览。部分覆盖区仅统计独立种子的参考 L0 中首碰概率为 5% 至 95% 的像素。GPU 耗时取 GPIS 渲染通道每帧 1 spp 的中位数，不含烘焙与加载。</p>
<section id="response">
<div class="bar"><h2>两种模型对降采样的响应差</h2><small>覆盖率 RMSE · 校正后，百分点</small></div>
<p>对每个像素，先用当前层的覆盖率减去同一模型的 L0 覆盖率，再比较 Macrofacet 和 Lattice 的变化量。数值越小，两者对降采样的响应越接近。此项固定使用各自 L0，已扣除两个模型在原始网格上的差异。</p>
<div class="scroll"><table><thead id="responseHead"></thead><tbody id="responseBody"></tbody></table></div>
</section>
<details id="uncertainty"><summary>查看均方误差与标准误</summary>
<p id="warning"></p>
<div class="scroll"><table>
<thead><tr><th>对照组</th><th>层级</th><th>亮度偏移 ± 标准误</th><th>覆盖率 MSE ± 标准误<br>百分点²</th><th>低频 HDR MSE ± 标准误</th></tr></thead>
<tbody id="errors"></tbody></table></div></details>
<section id="selfNoise">
<div class="bar"><h2>L0 采样噪声对照</h2><small id="split"></small></div>
<div class="scroll"><table>
<thead><tr><th>同一模型 L0 的两次估计</th><th>PSNR · dB</th><th>显示 MAE</th><th>前景 MAE</th><th>低频 MAE</th><th>亮度偏移</th><th>覆盖 MAE · 百分点</th></tr></thead>
<tbody id="noise"></tbody></table></div>
<p id="noiseText"></p>
</section>
<details open><summary>如何判断外观是否保持</summary>
<p>先选择“各自 L0”，比较同一个渲染器在不同网格下的结果。再切换到“统一 Lattice L0”查看距离原始 Lattice 图像还有多远。后一种比较同时包含输运模型、网格和采样带来的变化。Macrofacet GGX 与 Lattice 使用相同材质模型。理想导体还改变了材质，只用于对照。</p>
<p>显示 MAE 和 PSNR 在色调映射后计算。前景 MAE 以参考图的首碰覆盖率加权。低频 MAE 先对线性 HDR 做标准差为 2 像素的高斯平滑，再映射到显示域。亮度偏移是全图平均线性亮度相对参考的有符号变化。覆盖率为体积或隐式场的首碰概率，不计地面。</p>
<p id="correction"></p>
<p>“直接采样”抽取原网格参数。“仅投影均值”保留抽样得到的振幅和相关长度。“方差拟合”还补偿细节残差的方差。“梯度拟合”和“自相关拟合”分别根据平均梯度方差、多距离自相关重估标量相关长度。</p>
<p>顶部尺寸仅指 Dragon 的均值网格。原始振幅只随 Y 变化，相关长度只随 X 变化。拟合后的参数可能使用完整三维网格，因此相同的均值网格尺寸不保证显存占用相同。</p>
</details>
<script>
const {metrics:M,images}=/*DATA*/;
const el=id=>document.getElementById(id);
const create=tag=>document.createElement(tag);
const names={ggx:'Macrofacet GGX',lattice:'Lattice',conductor:'Macrofacet 理想导体',
  source:'原始网格',project:'仅投影均值',point:'直接采样',variance:'方差拟合',gradient:'梯度拟合',acf:'自相关拟合'};
const levels=Array.from(new Set(M.rows.map(r=>r.level))).sort((a,b)=>a-b);
const cases=new Map(M.rows.map(r=>[[r.model,r.level,r.method].join(),r]));
const lookup=(model,level=0,method='source')=>cases.get([model,level,level?method:'source'].join());
const state={mode:0,model:'ggx',method:M.methods.includes('project')?'project':M.methods[0],
             level:Math.max(...levels),target:'own',view:0,crop:0,extent:0};
const reference=r=>lookup(state.target==='own'?r.model:'lattice');
const fixed=(v,n=4)=>Number.isFinite(v)?v.toFixed(n):'—';
const pct=v=>(v>0?'+':'')+fixed(v*100,2)+'%';
const error=(r,key)=>r===reference(r)?0:r[state.target][key];
const corrected=(r,key,k=1,n=4)=>error(r,key)==null?'未检出':fixed(error(r,key)*k,n);
const colors=['#9fe3ce','#ffbf79','#ccacf7','#85baff','#ef8a9e'];
const crops=[[0,0,1],[.068,.135,3],[.34,.36,4]];

function buttons(id,label,options){
  const parent=el(id);
  parent.replaceChildren();
  parent.style.display=options.length?'flex':'none';
  if(label){
    const tag=create('small'); tag.textContent=label;
    parent.append(tag);
  }
  for(const [value,title] of options){
    const b=create('button');
    b.textContent=title;
    b.setAttribute('aria-pressed',String(value===state[id]));
    b.onclick=()=>{
      state[id]=value;
      if(id==='mode'){
        state.view=0;
        if(!value&&state.model==='lattice') state.model='ggx';
      }
      render();
    };
    parent.append(b);
  }
}

function controls(){
  const filters=state.mode===1;
  buttons('mode','',[[0,'模型对照'],[1,'过滤方法对照']]);
  buttons('model','',M.models.filter(m=>filters||m!=='lattice').map(m=>[m,names[m]+(filters?'':' vs Lattice')]));
  buttons('method','过滤',filters?[]:M.methods.map(m=>[m,names[m]]));
  buttons('level','网格',levels.map(l=>[l,'L'+l]));
  buttons('target','参考',[['own','各自 L0'],['lattice','统一 Lattice L0']]);
  buttons('view','预览',filters?[[0,'外观'],[1,'覆盖率'],[2,'绝对误差 ×4'],[3,'覆盖率差 ×4']]:
                                [[0,'外观与误差'],[1,'覆盖率与误差']]);
  buttons('crop','范围',[[0,'全图'],[1,'龙头 3×'],[2,'躯干 4×']]);
  buttons('extent','',[[0,'当前层'],[1,'全部层']]);
  const size=[1709,737,1173].map(n=>1+Math.ceil((n-1)/2**state.level));
  const width=lookup(state.model,state.level,state.method)?.voxel_px;
  el('dimensions').textContent='L'+state.level+'　均值网格 '+size.join(' × ')+
    (Number.isFinite(width)?'　平均投影约 '+fixed(width,2)+' 像素 / 体素':'');
  el('scope').textContent=(filters?names[state.model]:names[state.method])+'　·　'+
    (state.target==='own'?'对比同模型 L0':'对比 Lattice L0');
}

function thumbnail(row,title,channel,subtitle){
  const figure=create('figure'),caption=create('figcaption'),tag=create('small'),view=create('div');
  tag.textContent=subtitle;
  caption.append(title,tag);
  view.className='view'+(channel==='delta'?' difference':'');
  view.style.aspectRatio=M.width+'/'+M.height;
  const [x,y,z]=crops[state.crop];
  function put(r,key){
    const image=create('img');
    image.src='data:image/png;base64,'+images[r.preview[key]];
    image.alt=title+' '+subtitle;
    Object.assign(image.style,{width:100*z+'%',left:-100*x*z+'%',top:-100*y*z+'%',imageRendering:z>1?'pixelated':'auto'});
    view.append(image);
  }
  if(channel==='delta'){
    put(reference(row),'coverage');
    put(row,'coverage');
  }else put(row,channel);
  figure.append(caption,view);
  el('gallery').append(figure);
}

function gallery(series){
  const cov=state.view%2===1;
  const raw=cov?'coverage':'rgb', diff=cov?'delta':state.target;
  const stat=r=>cov?'覆盖 '+fixed(r.coverage*100,2)+'%':'Y '+fixed(r.mean_y);
  const deviation=r=>cov?'MAE '+fixed(r[state.target].cov_mae*100,3)+' 个百分点':'MAE '+fixed(r[state.target].mae);
  el('gallery').replaceChildren();
  const ref=r=>{
    const base=reference(r);
    thumbnail(base,names[base.model]+' · L0 参考',raw,stat(base));
  };
  if(state.mode) ref(lookup(state.model));
  for(const s of series){
    const r=s.at(state.level);
    if(!r) continue;
    if(!state.mode) ref(r);
    const title=s.name+' · L'+state.level;
    if(state.view<2) thumbnail(r,title,raw,stat(r));
    if(!state.mode||state.view>=2) thumbnail(r,state.mode?title:'绝对误差 ×4',diff,deviation(r));
  }
  el('description').textContent=(cov?'覆盖率越高越亮。差图由两张 8 位灰度预览相减后放大，表中误差用原始数据计算。':
    '误差图显示色调映射后的逐通道绝对差 ×4，包含采样噪声。')+
    (state.model==='conductor'?' 理想导体与 Lattice 的材质不同。':'')+
    (!state.level&&state.mode?' L0 只有一份原始数据，各方法共享。':'');
}

// Null corrected estimates do not connect to their neighbors.
function chart(series,title,value,precision){
  const vals=series.map(s=>levels.map(level=>{const r=s.at(level); return r?value(r):null;}));
  const max=Math.max(0,...vals.flat().filter(Number.isFinite));
  const y=v=>133-112*v/(max||1);
  const x=i=>70+(levels.length===1?0:278*i/(levels.length-1));
  let svg='<svg viewBox="0 0 380 165" role="img" aria-label="'+title+'"><g font-size="12" fill="#b2bfc8">';
  for(let i=0;i<=(max?2:0);i++){
    const v=i*max/2;
    svg+='<path stroke="#35424c" d="M62 '+y(v)+'h301"/><text text-anchor="end" x="56" y="'+(4+y(v))+'">'+fixed(v,precision)+'</text>';
  }
  levels.forEach((level,i)=>{
    if(state.level===level) svg+='<path d="M'+x(i)+' 13V136" stroke="#77939c" stroke-dasharray="3 3"/>';
    svg+='<text text-anchor="middle" x="'+x(i)+'" y="154">L'+level+'</text>';
  });
  vals.forEach((line,j)=>line.forEach((v,i)=>{
    if(!Number.isFinite(v)) return;
    if(Number.isFinite(line[i-1])){
      svg+='<path stroke="'+colors[j]+'" stroke-width="2" d="M'+x(i-1)+' '+y(line[i-1])+' L'+x(i)+' '+y(v)+'"/>';
    }
    svg+='<circle fill="'+colors[j]+'" cx="'+x(i)+'" cy="'+y(v)+'" r="'+(levels[i]===state.level?4.5:3)+'">'+
         '<title>'+series[j].name+' L'+levels[i]+' · '+fixed(v,precision+1)+'</title></circle>';
  }));
  const box=create('figure');
  box.innerHTML='<figcaption>'+title+'</figcaption>'+svg+'</g></svg>';
  el('charts').append(box);
}

function charts(series){
  el('legend').replaceChildren();
  series.forEach((s,i)=>{
    const label=create('span');label.style.color=colors[i];label.textContent=s.name;el('legend').append(label);
  });
  el('charts').replaceChildren();
  chart(series,'覆盖率 RMSE · 校正后，百分点',r=>{
    const e=error(r,'cov_rmse'); return e==null?null:100*e;
  },2);
  chart(series,'低频线性 HDR RMSE · 校正后',r=>error(r,'smooth_rmse'),4);
  chart(series,'GPU 耗时 · ms',r=>r.ms,2);
  el('note').textContent=(state.target==='own'?'各自 L0 基线与自身比较时，误差按定义为零。':
    '统一参考后，Macrofacet 的 L0 也可能有偏差。')+
    ' 如果某个校正值未检出或该组缺少测试数据，曲线会在该处断开。重合的曲线可在下表逐项查看。';
}

function populate(tr,values){
  for(const v of values){
    const cell=tr.insertCell();
    cell.textContent=v;
    if(v==='未检出') cell.className='muted';
  }
}
function displayed(d){
  return [d.psnr==null?'∞':fixed(d.psnr,2),fixed(d.mae),fixed(d.foreground_mae),fixed(d.lowpass_mae),pct(d.drift)];
}
function estimate(d,prefix,scale=1){
  const num=v=>v===0?'0':(v*scale).toExponential(2);
  return num(d[prefix+'_mse'])+' ± '+num(d[prefix+'_mse_se']);
}
function response(series){
  const subjects=series.filter(s=>s.at(0)?.model!=='lattice'&&s.at(0)?.response);
  el('response').hidden=!subjects.length;
  if(!subjects.length) return;
  el('responseHead').replaceChildren();
  el('responseBody').replaceChildren();
  const header=el('responseHead').insertRow();
  for(const name of ['对照组',...levels.map(l=>'L'+l)]){
    const cell=create('th');cell.textContent=name;header.append(cell);
  }
  for(const s of subjects){
    const row=el('responseBody').insertRow();
    populate(row,[s.name]);
    for(const l of levels){
      const d=s.at(l)?.response,cell=row.insertCell();
      if(!d){cell.textContent='—';continue;}
      cell.textContent=d.cov_rmse==null?'未检出':fixed(100*d.cov_rmse,3);
      if(l===state.level) cell.style.color='var(--accent)';
      if(d.cov_mse_se!=null) cell.title='MSE ± 标准误  '+estimate(d,'cov',10000)+' 平方百分点';
    }
  }
}
function table(series){
  el('rows').replaceChildren();
  el('errors').replaceChildren();
  el('uncertainty').hidden=true;
  const seen=new Set();
  for(const level of state.extent?levels:[state.level]){
    for(const s of series){
      const r=s.at(level);
      if(!r||seen.has(r)) continue;
      seen.add(r);
      const tr=el('rows').insertRow(),btn=create('button');
      btn.className='jump';
      btn.textContent=state.mode&&!level?'原始网格':s.name;
      tr.insertCell().append(btn);
      if(level===state.level) tr.className='selected';
      const d=r[state.target];
      populate(tr,['L'+level,...displayed(d),fixed(100*r.coverage,2)+'%',fixed(d.cov_mae*100,3),
                   corrected(r,'cov_rmse',100,3),corrected(r,'partial_cov_rmse',100,3),corrected(r,'smooth_rmse'),fixed(r.ms,2),
                   fixed(lookup(r.model).ms/r.ms,2)+'×']);
      if(d.cov_mse_se!=null&&d.smooth_mse_se!=null&&d.drift_se!=null){
        el('uncertainty').hidden=false;
        populate(el('errors').insertRow(),[btn.textContent,'L'+level,pct(d.drift)+' ± '+fixed(d.drift_se*100,2)+'%',
                                         estimate(d,'cov',10000),estimate(d,'smooth')]);
      }
      tr.onclick=()=>{state.level=level;render();el('dimensions').scrollIntoView({block:'center'});};
    }
  }
}

function render(){
  controls();
  const series=state.mode?M.methods.map(m=>({name:names[m],at:l=>lookup(state.model,l,m)})):
    [state.model,'lattice'].map(m=>({name:names[m],at:l=>lookup(m,l,state.method)}));
  gallery(series); charts(series); table(series); response(series);
}

el('meta').textContent=M.width+' × '+M.height+' 像素　·　每组 '+M.spp+' spp　·　'+M.batches+' 批';
el('dimensions').title='根据 Lattice L0 的首碰深度估算屏幕平行体素边长，再按覆盖率取平均。';
el('warning').textContent='覆盖率与低频 HDR 的标准误按批次用 Jackknife 法估计。只有 '+M.batches+' 批样本，标准误仅供判断量级。表中保留了校正后为负的均方误差估计。';
el('correction').textContent='校正后的两个 RMSE 分别针对首碰覆盖率和平滑后的线性 HDR。先对每批结果计算相对参考的差，再取不同独立批次差值的乘积平均，估计期望图像间的均方偏差。各批差值全部为零时记零。其余情况下，估计值为正时取平方根，非正时标记“未检出”。这不代表真实误差为零。少量极亮样本会使线性 HDR 指标波动，建议结合低频 MAE 阅读。';
if(M.noise){
  const n=M.noise_spp||M.spp/2;
  el('split').textContent='L0 两组不重复随机种子，各 '+n+' spp';
  el('noiseText').textContent='同一网格独立采样的差异用于估计噪声量级。'+
    (n!==M.spp?'这里每组采样数低于主表。':'')+'主表跨层比较使用配对随机种子，不能直接减去此表的误差。';
  for(const model of M.models){
    const d=M.noise[model];
    if(d) populate(el('noise').insertRow(),[names[model],...displayed(d),fixed(100*d.cov_mae,3)]);
  }
}else el('selfNoise').hidden=true;
render();
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    report(parser.parse_args().folder)
