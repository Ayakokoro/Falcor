"""Paired Lattice / Macrofacet comparison for intersecting checkerboards.

    python -B Scene/Checkerboards/CompareCrossed.py --angle 10 --grid 16 32 --size 16 64
"""
import argparse
import json
from pathlib import Path

import numpy as np

from CompareGPIS import DEFAULT, read_capture
from CompareMacrofacet import measure, table
from Generate import crossed_boards, write_png


CASES = {"aligned": "对齐", "complement": "互补"}
METHODS = {"pt": "网格 PT", "joint": "B · Lattice", "macro-joint": "B · Macrofacet",
           "signed": "C · Lattice", "macro-signed": "C · Macrofacet"}


def regions(boards, n):
    """Mask the common panel footprint independently of occupancy and methods."""
    eye = np.array([-2.28966, 1.61213, 3.45445])
    forward = np.array([0., .92085, 0.]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    y, x = (np.indices((n, n)) - .5*(n-1)) / (n*28.97056/24.)
    rays = forward + x[..., None]*right + y[..., None]*np.cross(forward, right)
    overlap = np.ones((n, n), bool)
    depths = {}
    for name, _, center, side, normal in boards:
        nx, _, nz = normal
        t = ((center-eye) @ normal)/(rays @ normal)
        p = eye-center + rays*t[..., None]
        overlap &= ((t > 0.) & (p[..., 1] >= 0.) & (p[..., 1] < side) &
                    (np.abs(p @ [nz, 0., -nx]) < .5*side))
        depths[name] = t
    # Measure lateral distance on the bisector plane through the intersection.
    axis = np.mean([b[4] for b in boards], axis=0)
    axis /= np.linalg.norm(axis)
    point = eye - rays*((eye @ axis)/(rays @ axis))[..., None]
    u = point @ [axis[2], 0., -axis[0]]
    # Use the same set of pixels across grid resolutions.
    tile = boards[0][3] / boards[0][1]
    near = overlap & (np.abs(u) <= 2*tile)
    outer = overlap & ~near
    return dict(overlap=overlap, near=near, outer=outer,
                red_front=outer & (depths["Red"] < depths["Green"]),
                green_front=outer & (depths["Green"] < depths["Red"]))


def compare(folder, masks, n):
    images = {key: read_capture(folder, key, n) for key in METHODS}
    ref = images["pt"]
    metrics = {}
    for key, pair in images.items():
        stats = measure(ref, pair)
        stats["regions"] = {}
        for label, mask in masks.items():
            t = pair[1][mask, 2]
            diff = t - ref[1][mask, 2]
            stats["regions"][label] = dict(pixels=len(t), mean_t=t.mean() if len(t) else None,
                                           t_mae=np.abs(diff).mean() if len(t) else None,
                                           bias=diff.mean() if len(t) else None)
        metrics[key] = stats
    return images, metrics


def test_beams(base):
    """Measure two-segment transmission and covariance on unseen ray bundles."""
    def covariance(x):
        return x[:, 2] - x[:, 0]*x[:, 1]

    scores = {}
    with np.load(base/"joint-test.npz") as data:
        ref = data["target"].astype(float)
        for key in METHODS:
            name = "target" if key == "pt" else (key.replace("-", "_") if "-" in key else "lattice_"+key)
            pred = data[name].astype(float)
            scores[key] = dict(mean_t=float(pred[:, 2].mean()), mean_cov=float(covariance(pred).mean()),
                               t_mae=float(np.abs(pred[:, 2]-ref[:, 2]).mean()),
                               cov_mae=float(np.abs(covariance(pred)-covariance(ref)).mean()))
    return scores


def mask_view(work, grid, n, masks):
    rgb = np.full((n, n, 3), (232, 237, 238), np.uint8)
    for key, color in (("near", (33, 62, 92)), ("red_front", (215, 133, 114)), ("green_front", (83, 166, 135))):
        rgb[masks[key]] = color
    path = f"regions-{grid}-{n}.png"
    write_png(work/path, n, n, rgb.tobytes())
    return path


# Small 5x7 labels keep exported PNGs self-contained without requiring Pillow.
FONT = dict(zip(" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-", (
    "0000000000", "7e0909097e", "7f49494936", "3e41414122", "7f4141221c", "7f49494941",
    "7f09090901", "3e4141497a", "7f0808087f", "00417f4100", "2040413f01", "7f08142241",
    "7f40404040", "7f020c027f", "7f0408107f", "3e4141413e", "7f09090906", "3e4151215e",
    "7f09192946", "4649494931", "01017f0101", "3f4040403f", "1f2040201f", "7f2018207f",
    "6314081463", "0304780403", "6151494543", "3e4549513e", "00427f4000", "4261514946",
    "2241494936", "1814127f10", "2745454539", "3c4a494930", "0171090503", "3649494936",
    "064949291e", "0060600000", "0808080808")))


def caption(box, label, color):
    columns = bytes.fromhex("00".join(FONT[c] for c in label))
    mask = np.unpackbits(np.frombuffer(columns, np.uint8)[:, None], axis=1, bitorder="little").T[:7]
    mask = mask.repeat(2, 0).repeat(2, 1).astype(bool)
    y, x = (np.array(box.shape[:2])-mask.shape)//2
    box[y:y+mask.shape[0], x:x+mask.shape[1]][mask] = color


def montage(path, rows, transmission=False):
    side, gap, left, top = 256, 6, 168, 46
    canvas = np.full((top+len(rows)*(side+gap), left+len(METHODS)*(side+gap), 3),
                     (232, 237, 238), np.uint8)
    ink, white = (20, 51, 60), (246, 253, 253)
    canvas[:top-gap] = ink
    caption(canvas[:top-gap, :left], "TRANSMISSION" if transmission else "RADIANCE", white)
    for j, label in enumerate(("MESH PT", "B - LATTICE", "B - MACROFACET", "C - LATTICE", "C - MACROFACET")):
        x = left+j*(side+gap)
        caption(canvas[:top-gap, x:x+side], label, white if j < 3 else (125, 234, 202))
    for i, (case, grid, n, images) in enumerate(rows):
        y = top+i*(side+gap)
        panel = canvas[y:y+side, :left-gap]
        panel[:] = (207, 237, 228) if case == "aligned" else (240, 226, 202)
        for line, label in enumerate((case.upper(), f"GRID {grid}", f"{n} X {n}")):
            caption(panel[82+line*32:114+line*32], label, ink)
        zoom = np.arange(side)*n//side
        for j, (rgb, events) in enumerate(images.values()):
            if transmission:
                pixels = events[..., 2:3]
            else:
                v = rgb.clip(0., 1.)
                pixels = np.where(v <= .0031308, 12.92*v, 1.055*v**(1./2.4)-.055)
            x = left+j*(side+gap)
            canvas[y:y+side, x:x+side] = np.rint(255*pixels[zoom[:, None], zoom].clip(0., 1.))
    write_png(path, canvas.shape[1], canvas.shape[0], canvas.tobytes())


def report(work, result):
    views, masks, full, spatial, contrasts, beams = [], [], [], [], [], []
    center = []
    for entry in result["beams"]:
        for key, stats in entry["methods"].items():
            beams.append([CASES[entry["case"]], entry["grid"], "网格求交" if key == "pt" else METHODS[key],
                          *[f"{stats[k]:.4f}" for k in ("mean_t", "mean_cov", "t_mae", "cov_mae")]])
    for case, title in CASES.items():
        for file, view in (("overview", "正视"), ("side", "斜视")):
            path = f"{case}/{file}.png"
            if (work/path).exists():
                views.append(f'<a href="{path}">{title} · {view}<img src="{path}" alt="{title} {view}"></a>')
    for entry in result["captures"]:
        case, grid, n = (entry[k] for k in ("case", "grid", "size"))
        label = [CASES[case], grid, n]
        for key, values in entry["methods"].items():
            if key == "pt":
                continue
            full.append([*label, METHODS[key], *[f"{values[k]:.5f}" for k in
                                                ("rgb_rmse", "t_mae", "red_mae", "green_mae")]])
            areas = [values["regions"][k] for k in ("near", "outer", "red_front", "green_front")]
            spatial.append([*label, METHODS[key], *[f"{a['t_mae']:.5f} ({a['pixels']})" if a["pixels"] else "—"
                                                   for a in areas]])
        if case == "aligned":
            masks.append(f'<span>{grid}³ · {n}²<img src="{entry["region_map"]}" alt="分区图"></span>')
            paired = next(r for r in result["captures"] if r["grid"] == grid and
                          r["size"] == n and r["case"] == "complement")
            if n == max(r["size"] for r in result["captures"]):
                for key in METHODS:
                    a, b = (r["methods"][key]["regions"]["near"]["mean_t"] for r in (entry, paired))
                    if a is not None:
                        center.append([grid, METHODS[key], f"{a:.2%}", f"{b:.2%}", f"{100*(a-b):+.2f}"])
            for region, name in (("overlap", "共同投影"), ("near", "交线附近"), ("outer", "两侧")):
                deltas = []
                for key in METHODS:
                    a, b = (r["methods"][key]["regions"][region] for r in (entry, paired))
                    deltas.append(f"{a['mean_t']-b['mean_t']:+.3f}" if a["pixels"] else "—")
                contrasts.append([grid, n, name, *deltas])
    header = ("网格", "图像", "范围", *METHODS.values())
    fields = ("排布", "网格", "图像", "方法")
    samples = {(r["pt_spp"], r["gpis_spp"]) for r in result["captures"]}
    settings = ""
    if len(samples) == 1 and all(next(iter(samples))):
        pt, gpis = next(iter(samples))
        settings = f"网格 PT 为 {pt} spp，两种 GPIS 渲染均为 {gpis} spp。"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>交叉棋盘 · 联合透射率</title>
<style>
body{{margin:auto;max-width:1260px;background:#f6f9fa;color:#14333c;padding:3vw;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}}
h1,h2{{line-height:1.3}}h2{{margin:1.7em 0 .5em;font-size:22px}}p,nav{{font-size:14px;color:#425e65}}
a{{color:#026756}}nav,.views{{display:flex;gap:16px;flex-wrap:wrap}}.views a{{flex:1;min-width:160px;text-align:center}}
.views span{{width:150px;text-align:center;font-size:14px}}.views span img{{image-rendering:pixelated}}.views{{justify-content:center}}
img{{width:100%;display:block;margin-top:8px}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;
background:white;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums;text-align:right}}
th,td{{padding:8px 12px;border-bottom:1px solid #dbe5e6}}th{{background:#14333c;color:white;font-weight:500}}
tbody tr:nth-child(even){{background:#eaf1f3}}th:first-child,td:first-child{{text-align:left}}
summary{{cursor:pointer;color:#026756}}details{{margin:1em 0}}
</style><main>
<h1>{result['angle']:g}° 交叉棋盘 · 对齐与互补</h1>
<p>两块 32 × 32 的棋盘绕竖直交线穿插，近板随左右位置交换。对齐和互补描述棋盘自身的实格排布。透视和交角会改变两层在图像中的重叠。每张对比图的网格列表示几何场最长边的体素数，图像列表示图像边长。</p>
<nav><a href="comparison.png">彩色对比</a><a href="transmittance.png">透射率图</a><a href="metrics.json">原始指标</a></nav>
<div class="views">{''.join(views)}</div>
<h2>交线附近的透射率 · {max(r["size"] for r in result["captures"])}² 像素</h2>
<p>两组只有绿板的实格与孔洞互换。对齐时从一个孔可直接望到另一块板上的孔，互补时同一方向通常被挡住。最后一列测量两种排布的平均透射率之差。</p>
{table(("网格", "方法", "对齐", "互补", "差值（百分点）"), center)}
<h2>排布变化能否反映在透射率上</h2>
<p>表中数值为对齐场景减互补场景的平均透射率差 ΔT。越接近网格 PT 列，越能保持排布改变后两板同时透过的差异。B 只拟合均值与振幅，C 加入带符号的共享高斯分量。两种渲染器使用相同的拟合场。Macrofacet 使用局部消光率积分，C 的混合角也参与计算局部梯度统计。</p>
<p>只保留像素中心射线穿过两板外框的共同投影，包含孔洞。中心射线与两板角平分面相交处，到竖直交线的横向距离不超过两格棋盘宽度（0.125）的区域记作交线附近，其余为两侧。相同图像分辨率下，各体素网格使用相同的分区。</p>
<div class="views">{''.join(masks)}</div>
<p>深蓝表示交线附近，红、绿表示按平面深度判断的近板，灰色区域不计入分区统计。</p>
{table(header, contrasts)}
<h2>同场渲染</h2>
<p>{settings}每组上排为对齐，下排为互补。图像按最近邻放大。彩色图裁剪至 [0, 1] 后编码为 sRGB，透射率图使用从黑到白的线性灰度。T 统计相机射线未命中任何棋盘的概率，包含射到地面的情况。</p>
<img src="comparison.png" alt="对齐与互补棋盘的网格 PT、Lattice、Macrofacet 对比">
<details><summary>显示透射率图</summary><img src="transmittance.png" alt="各组的透射率"></details>
<h2>相对网格 PT 的分区透射率 MAE</h2>
<p>括号内为像素数。红板在前和绿板在前两列仅拆分两侧区域，按射线穿过棋盘所在平面的先后顺序判断，忽略该处是否为孔。</p>
{table((*fields, "交线附近", "两侧", "红板在前", "绿板在前"), spatial)}
<h2>全图误差</h2>
<p>RGB RMSE 使用未裁剪的线性 RGB。网格 PT 记录首碰板色，两种 GPIS 渲染器采用首碰体素材质的红绿混合权重。误差包含采样噪声。</p>
{table((*fields, "RGB RMSE", "T MAE", "首碰红 MAE", "首碰绿 MAE"), full)}
<h2>独立多方向射线束测试</h2>
<p>每组测试 1,024 束，每束 24 条平行子射线。按两个平面交点的中点切分每条射线，计算每束的前段、后段、整段透射率 T₁、T₂、T₁₂。协方差为 T₁₂ − T₁T₂，表中先逐束计算再取平均。正负误差会抵消，另列逐束绝对误差。这里使用训练程序的数值近似，和上面的实际渲染分开评估。</p>
<p>当两板距离很近，分段中点可能仍在随机几何内部。此时同一次遮挡可能同时影响两段，分段协方差也会包含这一效应。</p>
{table(("排布", "网格", "方法", "平均 T₁₂", "平均协方差", "T₁₂ MAE", "协方差 MAE"), beams)}
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle", type=float, default=10.)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--grid", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--size", nargs="+", type=int, default=[16, 64])
    args = parser.parse_args()
    work = args.work or DEFAULT.parent/f"crossed{args.angle:g}"
    boards = crossed_boards(args.angle)
    result = dict(angle=args.angle, captures=[], beams=[])
    rows = []
    for grid in args.grid:
        for n in args.size:
            for case in CASES:
                base = work/case/"gpis"/str(grid)
                h = json.loads((base/"base/field.json").read_text(encoding="utf8"))["voxel_size"]
                if n == args.size[0]:
                    result["beams"].append(dict(case=case, grid=grid, methods=test_beams(base)))
                masks = regions(boards, n)
                if case == "aligned":
                    reference_masks = masks
                    path = mask_view(work, grid, n, masks)
                elif not all(np.array_equal(masks[k], v) for k, v in reference_masks.items()):
                    raise ValueError("The two cases must share region masks to measure transmission contrast.")
                images, metrics = compare(base/str(n), masks, n)
                rows.append((case, grid, n, images))
                pt, gpis = [json.loads(p.read_text(encoding="utf8"))["spp"] if p.exists() else None
                            for p in (work/case/"pt/settings.json", base/str(n)/"settings.json")]
                result["captures"].append(dict(case=case, grid=grid, size=n, voxel_size=h, methods=metrics,
                                               pt_spp=pt, gpis_spp=gpis, region_map=path))
    montage(work/"comparison.png", rows)
    montage(work/"transmittance.png", rows, True)
    (work/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    (work/"report.html").write_text(report(work, result), encoding="utf8")
    print(work/"report.html")


if __name__ == "__main__":
    main()
