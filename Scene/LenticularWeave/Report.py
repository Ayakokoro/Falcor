"""Measure print recovery and build a self-contained comparison with local renders."""
import argparse
import base64
import json

import numpy as np

from Generate import HERE, OUT, YARN_SLOPE, asset_dir

NAMES = {
    "integrated": "网格 · 可见区间积分",
    "mesh": "网格 · GBufferRT",
    "flat": "均值平面 + 平均色",
    "average": "单核 + 平均色",
    "single": "单核 · Logit 总坡度",
    "dualTotal": "双核 · Logit 总坡度",
    "dual": "双核 · Logit 主坡度",
    "switch1": "单核 · 软切换总坡度",
    "switchTotal": "双核 · 软切换总坡度",
    "switch2": "双核 · 软切换主坡度",
    "macroTotal": "Macrofacet · Logit 总坡度",
    "macro": "Macrofacet · Logit 主坡度",
    "macroSwitchTotal": "Macrofacet · 软切换总坡度",
    "macroSwitch": "Macrofacet · 软切换主坡度",
}
LIT = {"lit-pt": "三角网格 · PT", **{"lit-"+k: NAMES[k] for k in
       ("single", "switchTotal", "switch2", "macroSwitchTotal", "macroSwitch")}}
TAGS = [f"x{angle:+03d}" for angle in range(-60, 61, 15)] + ["z+45"]


def mask(coverage):
    """Remove the silhouette, closed backing and four boundary pixels."""
    inside = coverage > .999
    for _ in range(4):
        inside &= (np.roll(inside, 1, 0) & np.roll(inside, -1, 0) &
                   np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
    return inside


def measure(folder):
    with np.load(folder / "flat.npz") as plane:
        roi = mask(plane["rgba"][..., 3])
        a, b = plane["a"][roi].astype(float), plane["b"][roi].astype(float)
    if len(a) < 256 or np.square(b-a).sum() <= 0:
        raise ValueError("Insufficient interior contrast")
    with np.load(folder / "integrated.npz") as mesh:
        cover = mesh["rgba"][roi, 3]
        if np.max(abs(cover-1)) > .01:
            raise ValueError("Inaccurate geometric quadrature")
        ref = mesh["rgba"][roi, :3] / cover[:, None]
        visible = float(np.mean(mesh["b_visibility"][roi] / cover))
    result = {}
    for name in NAMES:
        with np.load(folder / (name+".npz")) as field:
            rgba = field["rgba"][roi]
            if not np.isfinite(rgba).all() or rgba[:, 3].min() < .99:
                raise ValueError(f"Bad coverage for {folder}/{name}")
            rgb = rgba[:, :3] / rgba[:, 3:4]
            # Project onto the line between the two filtered print
            # templates. Do not clamp, so overcontrast remains observable.
            mix = float(np.sum((rgb-a)*(b-a))/np.square(b-a).sum())
            stats = dict(b=mix, mae=float(np.mean(abs(rgb-ref))),
                         off_line=float(np.mean(abs(rgb-a-mix*(b-a)))))
            if "frame_ms" in field:
                stats["frame_ms"] = float(field["frame_ms"])
            if "spp" in field:
                stats["spp"] = int(field["spp"])
            result[name] = stats
    if abs(result["integrated"]["b"] - visible) > .015:
        raise ValueError("Print mixture is inconsistent with triangle visibility")
    return dict(samples=int(roi.sum()), mesh_visibility=visible, methods=result)


def summarize(views):
    summary = {}
    for name in NAMES:
        cases = [v["methods"][name] for key, v in views.items() if key[0] == "x"]
        ref = [v["methods"]["integrated"] for key, v in views.items() if key[0] == "x"]
        def b(tag):
            return views[tag]["methods"][name]["b"]
        row = dict(mae=float(np.mean([x["mae"] for x in cases])),
                   delta_b=float(np.mean([abs(x["b"]-r["b"]) for x, r in zip(cases, ref)])),
                   off_line=float(np.mean([x["off_line"] for x in cases])),
                   contrast45=b("x+45")-b("x-45"), leak45=.5*(1+b("x-45")-b("x+45")),
                   along_b=b("z+45"), center_b=b("x+00"))
        if "frame_ms" in cases[0]:
            row["ms"] = float(np.median([x["frame_ms"] for x in cases]))
        summary[name] = row
    return summary


def repeat_measure(root, check):
    """Compare a disjoint seed range on the same interior and templates."""
    if check is None:
        return {}
    results = {}
    for method in ("switch1", "switchTotal", "switch2", "macroSwitchTotal", "macroSwitch"):
        errors, mix, counts = [], [], set()
        for tag in TAGS[:-1]:
            view = root / "views" / tag
            with np.load(view / "flat.npz") as flat:
                roi = mask(flat["rgba"][..., 3])
                a, b = flat["a"][roi].astype(float), flat["b"][roi].astype(float)
            with np.load(view / "integrated.npz") as mesh:
                ref = mesh["rgba"][roi, :3]/mesh["rgba"][roi, 3:4]
            with np.load(check / tag / (method+".npz")) as run:
                count, seed = int(run["spp"]), int(run["seed"])
                counts.add((count, seed))
                with np.load(view / (method+".npz")) as base:
                    start, length = int(base["seed"]), int(base["spp"])
                    if seed < start+length and start < seed+count:
                        raise ValueError(f"Overlapping frame seeds for {method} at {tag}")
                rgb = run["rgba"][roi, :3]/run["rgba"][roi, 3:4]
                errors.append(np.abs(rgb-ref).mean())
                mix.append(np.sum((rgb-a)*(b-a))/np.square(b-a).sum())
        if len(counts) != 1 or not np.isfinite(errors).all():
            raise ValueError("Inconsistent repeat data")
        spp, seed = counts.pop()
        results[method] = dict(spp=spp, seed=seed, mae=float(np.mean(errors)), contrast45=mix[7]-mix[1])
    return results


def collect(root, check=None):
    info = json.loads((root / "fit.json").read_text(encoding="utf-8"))
    views = {tag: measure(root / "views" / tag) for tag in TAGS}
    summary = summarize(views)
    with np.load(root / "views/x+00/integrated.npz") as q:
        info.update(width=int(q["rgba"].shape[1]), height=int(q["rgba"].shape[0]),
                    order=int(q["order"]), vertical=int(q["vertical"]))
    with np.load(root / "views/x+00/lit-pt.npz") as pt:
        info["pt_spp"] = int(pt["spp"])
    print("Yarn slope", round(info["slope_s"], 2))
    print(f"{'Case':20}  RGB MAE    B MAE   C(45)   leak    along  median ms")
    for name, row in summary.items():
        print(f"{name:20} {row['mae']:8.5f} {row['delta_b']:8.5f} {row['contrast45']:7.4f}"
              f" {row['leak45']:7.4f} {row['along_b']:7.4f} {row.get('ms', 0):7.3f}")
    result = dict(info=info, views=views, summary=summary, repeat=repeat_measure(root, check))
    (root / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def embed(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def figures(root):
    images = {}
    images["geometry"] = {name: embed(root / "views/geometry" / (name+".png")) for name in ("detail", "edge")}
    for tag in TAGS:
        names = list(NAMES)
        if tag in ("x-45", "x+00", "x+45"):
            names.extend(LIT)
        images[tag] = {name: embed(root / "views" / tag / (name+".png")) for name in names}
    return images


def contact_sheet(data):
    """Compact two-condition summary. All tiles are the native render buffers."""
    if len(data) != 2:
        return
    rows = [("integrated", "精细网格", "可见区间积分"),
            ("switchTotal", "Lattice", "双核 · 总坡度"),
            ("switch2", "Lattice", "双核 · 主坡度"),
            ("macroSwitchTotal", "Macrofacet", "固定上界 · 总坡度"),
            ("macroSwitch", "Macrofacet", "固定上界 · 主坡度")]
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>褶面印花 · 三个视角</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#111c31;color:#f6f7f4;font:17px "Segoe UI","Microsoft YaHei",sans-serif}
main{width:1610px;margin:auto;padding:25px 25px 16px}
header,footer{display:flex;align-items:center;justify-content:space-between}
header{margin:0 0 21px}h1{margin:0;font-size:29px;letter-spacing:.02em}
header span{letter-spacing:.14em;color:#6ce9c4;font:bold 15px Consolas,monospace}
section{display:grid;grid-template-columns:168px 684px 684px;gap:9px 12px;align-items:center}
p{margin:0;font-size:19px}p span,small{display:block;color:#bfcde0;font-size:15px;margin-top:5px}
b{background:#22344a;padding:9px;color:#6ce9c4;border-radius:5px;text-align:center}
b:last-of-type{color:#ffad91}div{display:flex;gap:6px}div span{font:16px Consolas;color:#c6d1e2;width:224px;text-align:center}
img{width:224px;height:140px;display:block;border-radius:3px}footer{font-size:15px;color:#d4e2ef;margin-top:17px}
</style><main><header><h1>褶面印花 &nbsp;·&nbsp; 细起伏改变了哪一面可见</h1><span>FALCOR &nbsp;/&nbsp; LENTICULAR WEAVE</span></header><section><i></i>"""
    for run in data:
        info = run["info"]
        html += f'<b>细起伏坡度 × {info["slope_s"]:.2f}　·　细尺度占梯度方差 {1-info["fold_fraction"]:.1%}</b>'
    html += "<i></i>" + "<div><span>−45°</span><span>0°</span><span>+45°</span></div>"*2
    for method, name, desc in rows:
        html += f"<p>{name}<span>{desc}</span></p>"
        for run in data:
            html += "<div>" + "".join(f'<img alt="{name} {tag}" src="{run["images"][tag][method]}">'
                                     for tag in ("x-45", "x+00", "x+45")) + "</div>"
    info = data[0]["info"]
    spp = data[0]["views"]["x+00"]["methods"]["switch2"]["spp"]
    html += (f'</section><footer><span>同一套印花与软切换函数　·　首碰反照率　·　{info["width"]} × {info["height"]}　·　{int(spp)} spp</span>'
             '<span>左侧睁眼与圆点　/　右侧闭眼与条纹</span></footer></main></html>')
    (OUT / "comparison.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slopes", type=float, nargs="+", default=[YARN_SLOPE, 2.])
    parser.add_argument("--repeat", action="store_true", help="Include the independent 1536 spp runs")
    args = parser.parse_args()
    data = []
    for slope in args.slopes:
        if args.repeat and slope not in (YARN_SLOPE, 2.):
            parser.error("Independent runs are indexed only for the two packaged slopes")
        root = asset_dir(slope)
        check = OUT / ("check" if slope == YARN_SLOPE else "checkStrong") if args.repeat else None
        row = collect(root, check)
        row["images"] = figures(root)
        data.append(row)
    body = (HERE / "Report.html").read_text(encoding="utf-8")
    payload = dict(data=data, names=NAMES, lit=LIT, angles=TAGS)
    contact_sheet(data)
    (OUT / "report.html").write_text(body.replace("/*DATA*/null", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")
    print(OUT / "report.html")


if __name__ == "__main__":
    main()
