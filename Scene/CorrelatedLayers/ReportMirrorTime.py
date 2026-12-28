"""Build an offline comparison from four ValidateMirrorTime.py captures.

    python -B Scene/CorrelatedLayers/ReportMirrorTime.py
    python -B Scene/CorrelatedLayers/ReportMirrorTime.py --folder build/FCC/MirrorGradient/time10
"""
import argparse
from html import escape
import json
from pathlib import Path
from string import Template

import numpy as np


DEFAULT = Path(__file__).resolve().parents[2] / "build/FCC/MirrorGradient/time10"
NAMES = {"fcc": "FCC Cached", "recache": "ReCache", "bsdf": "一维 Lattice · 原始", "mis": "一维 Lattice · MIS"}
METRICS = ("elapsed_s", "spp", "ms_per_spp", "spp_per_s", "mean_y", "se_y", "variance_mean_y", "rms_noise_y")


def read_results(folder):
    common, results = None, {}
    for key in NAMES:
        r = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
        settings = r["settings"]
        config = {k: r[k] for k in ("width", "height", "gpu", "seed", "budget_s", "warmup")}
        config.update(size=settings["shaderballSize"], env_scale=settings["shaderballEnvScale"])
        if r["method"] != key or not settings["shaderballReference"] or (common and common != config):
            raise ValueError(f"Inconsistent capture settings in {key}.json")
        common = config
        if not (folder / f"{key}.png").is_file():
            raise FileNotFoundError(folder / f"{key}.png")
        if (r["spp"] <= 0 or sum(b["spp"] for b in r["blocks"]) != r["spp"] or len(r["blocks"]) < 2 or
                not np.isclose(r["ms_per_spp"] * r["spp"], r["elapsed_s"] * 1000)):
            raise ValueError(f"Inconsistent frame statistics in {key}.json")
        with np.load(folder / f"{key}.npz") as data:
            rgb, var = data["rgb"], data["variance_mean_y"]
            if (rgb.shape != (r["height"], r["width"], 3) or var.shape != rgb.shape[:2] or
                    not np.isfinite(rgb).all() or not np.isfinite(var).all() or np.any(var < 0) or
                    not np.isclose((rgb @ [.2126, .7152, .0722]).mean(), r["mean_y"]) or
                    not np.isclose(var.mean(), r["variance_mean_y"]) or
                    not np.isclose(np.sqrt(var.mean()), r["rms_noise_y"])):
                raise ValueError(f"Invalid linear RGB or variance in {key}.npz")
        results[key] = {k: r[k] for k in METRICS}
        results[key].update(batches=len(r["blocks"]), first64_check=r.get("first64_check"))
    return dict(scene="DragonGPIS", **common, results=results)


def has_preview(folder, report):
    """Only offer the old 64 spp run when the framing, emitter and seeds match."""
    preview = folder.parent / "global64"
    try:
        ref = json.loads((preview / "report.json").read_text(encoding="utf-8"))
        a = ref["args"]
        return (ref["scene"] == report["scene"] and ref["total_spp"] == 64 and a["seed"] == [report["seed"]]
                and all(a[k] == report[k] for k in ("width", "height", "size", "env_scale"))
                and all((preview / f"{k}.png").is_file() for k in NAMES))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def other_budgets(folder, report):
    """Only compare complete runs of this setup with a different wall-time budget."""
    for path in sorted(folder.parent.glob("time*/report.json")):
        if path.parent.resolve() == folder.resolve():
            continue
        try:
            peer = json.loads(path.read_text(encoding="utf-8"))
            seconds = float(peer["budget_s"])
            if (path.parent.name == f"time{seconds:g}" and 0 < seconds < np.inf and seconds != report["budget_s"]
                    and all(peer[k] == report[k] for k in ("scene", "width", "height", "size", "env_scale", "seed", "gpu"))
                    and all((path.parent / f"{k}.png").is_file() and peer["results"][k]["spp"] > 0 for k in NAMES)):
                yield seconds, peer["results"]
        except (OSError, ValueError, KeyError, TypeError):
            continue


def render(report, preview, peers=()):
    rows = report["results"]
    duration = report["budget_s"]
    budget = f"{duration / 60:g} 分钟" if duration % 60 == 0 else f"{duration:g} 秒"

    def options(default):
        items = [f'<option value="{k}.png"{" selected" if k == default else ""}>{name} · {rows[k]["spp"]:,} spp</option>'
                 for k, name in NAMES.items()]
        for seconds, runs in peers:
            choices = ''.join(f'<option value="../time{seconds:g}/{k}.png">{name} · {seconds:g} 秒 · {runs[k]["spp"]:,} spp</option>'
                              for k, name in NAMES.items())
            items.append(f'<optgroup label="同场景 · {seconds:g} 秒">{choices}</optgroup>')
        if preview:
            old = ''.join(f'<option value="../global64/{k}.png">{name} · 64 spp</option>' for k, name in NAMES.items())
            items.append(f'<optgroup label="同场景 · 64 spp">{old}</optgroup>')
        return ''.join(items)

    figures, table = [], []
    largest = max(r["rms_noise_y"] for r in rows.values()) or 1.
    for k, name in NAMES.items():
        r = rows[k]
        figures.append(f'<a href="{k}.png"><img src="{k}.png" alt="{name}">'
                       f'<span>{name}</span><small>{r["spp"]:,} spp</small></a>')
        table.append(f'<tr><th scope="row">{name}</th><td>{r["elapsed_s"]:.3f}</td><td>{r["spp"]:,}</td>'
                     f'<td>{r["ms_per_spp"]:.3f}</td><td>{r["mean_y"]:.6f} ± {r["se_y"]:.6f}</td>'
                     f'<td>{r["variance_mean_y"]:.5g}</td><td>{r["rms_noise_y"]:.5g}'
                     f'<i style="width:{100 * r["rms_noise_y"] / largest:.2f}%"></i></td>'
                     f'<td><a href="{k}.npz" download>NPZ</a> · <a href="{k}.json" download>JSON</a></td></tr>')
    return PAGE.substitute(budget=budget, gpu=escape(report["gpu"]), resolution=f'{report["width"]:d} × {report["height"]:d}',
                           size=f'{report["size"]:g}', env=f'{report["env_scale"]:g}', warmup=f'{report["warmup"]:d}',
                           left=options("fcc"), right=options("recache"), table=''.join(table), gallery=''.join(figures),
                           extra=" 选项末尾可回看同一场景的 64 spp 图像。" if preview else "")


PAGE = Template("""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dragon · $budget等时渲染</title>
<style>
*{box-sizing:border-box}body{color:#ecf3f2;background:#101619;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;margin:28px auto 46px;padding:0 16px;max-width:1072px}
h1,h2{line-height:1.3;margin:0}h1{font-size:clamp(21px,3vw,30px)}h2{font-size:19px;margin:24px 0 11px}
p,small{color:#afc0c6}p{margin:9px 0 15px}small{font-size:13px}a{color:#91e1cc;text-decoration:none}a:hover{text-decoration:underline}
header,nav{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
header span{padding:4px 12px;background:#203734;border-radius:5px;color:#a0eed9;font-weight:600}
nav{margin:18px 0 8px}label{display:flex;gap:8px;align-items:center;max-width:100%}
select{min-width:0;border-radius:5px;border:1px solid #506063;padding:6px 9px;background:#1c272c;color:#fff;font:inherit}
img{width:100%;display:block}figure{position:relative;--split:50%;margin:0 0 6px;background:black}
#leftImage{position:absolute;inset:0;clip-path:inset(0 calc(100% - var(--split)) 0 0)}
figure b{position:absolute;left:var(--split);inset-block:0;border-left:2px solid #fff}
figure b:after{content:"‹ ›";position:absolute;top:50%;transform:translate(-50%,-50%);white-space:nowrap;text-align:center;
font:24px/38px sans-serif;width:38px;border:1px solid #fff;border-radius:50%;background:#152329df}
input{opacity:0;position:absolute;inset:0;width:100%;height:100%;margin:0;cursor:ew-resize;touch-action:pan-y}
figure:focus-within{outline:2px solid #91e1cc}section{display:grid;grid-template-columns:1fr 1fr;gap:16px}
section img{margin-bottom:4px}section small{float:right}div{overflow-x:auto}
table{border-collapse:collapse;white-space:nowrap;width:100%;text-align:right;font-size:14px}
th,td{font-weight:400;padding:9px 6px;border-bottom:1px solid #384349}th:first-child{text-align:left}
thead{color:#b6c7cd;background:#192429}i{display:block;min-width:1px;margin:2px 0 0 auto;background:#91e1cc;height:3px}
@media(max-width:720px){section{grid-template-columns:1fr}label{width:100%;font-size:13px}select{flex:1}}
</style>
<header><h1>Dragon · 镜面反射等时对照</h1><span>每种方法 $budget</span></header>
<p>$resolution　·　方灯边长 $size　·　环境倍率 $env　·　无地面和方向光　·　$gpu</p>
<nav>
<label>左图 <select id="left">$left</select></label>
<label>右图 <select id="right">$right</select></label>
</nav>
<figure id="viewer">
<img id="rightImage" src="recache.png" alt="ReCache"><img id="leftImage" src="fcc.png" alt="FCC Cached">
<b aria-hidden="true"></b><input id="split" type="range" min="0" max="100" step=".1" value="50" aria-label="左右图像分隔线">
</figure>
<small>拖动分隔线比较细节。左右两图可分别切换。$extra</small>
<h2>等时测量</h2>
<div><table><thead><tr><th>方法</th><th>实测秒数</th><th>spp</th><th>ms/spp</th><th>平均亮度 ± SE</th>
<th>残余方差</th><th>RMS 噪声</th><th>下载数据</th></tr></thead><tbody>$table</tbody></table></div>
<p>实测耗时包含随机场生成、追踪、累积和计时期间的同步与回读，排除加载和 $warmup 帧预热。ms/spp 为实测时间除以完成的采样数。
<a href="report.json" download>下载汇总 JSON</a></p>
<p>统计使用线性亮度，SE 为全图平均亮度的标准误。按各批次的采样数加权估计最终图中每个像素的方差，再对全图取平均，开平方得到 RMS 噪声。
这些数值只衡量各方法自身的随机误差。本实验没有真值图，无法据此判断模型偏差或还原准确度。</p>
<h2>四组等时原图</h2>
<p>FCC 与 ReCache 使用全局场原生梯度。一维 Lattice 分别使用原始采样和横向梯度 MIS。所有图片使用同一色调映射，未降噪。点击打开 PNG，表格中的 NPZ 包含线性 RGB 和方差图。</p>
<section>$gallery</section>
<script>
const byId=id=>document.getElementById(id);
for(const side of ['left','right']){
  const choice=byId(side),image=byId(side+'Image');
  choice.onchange=()=>{ image.src=choice.value; image.alt=choice.selectedOptions[0].textContent };
  choice.onchange();
}
const split=byId('split');
split.oninput=()=>byId('viewer').style.setProperty('--split',split.value+'%');
split.oninput();
</script></html>""")


def main(folder):
    report = read_results(folder)
    page = render(report, has_preview(folder, report), list(other_budgets(folder, report)))
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (folder / "index.html").write_text(page, encoding="utf-8")
    print(folder / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    main(parser.parse_args().folder)
