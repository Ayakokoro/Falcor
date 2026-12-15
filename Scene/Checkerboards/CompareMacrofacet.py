"""Compare paired Lattice and Macrofacet renders of the same Checkerboards fields."""
import argparse
import json
from pathlib import Path

import numpy as np

from CompareGPIS import DEFAULT, SIDE, SIZES, display, read_capture
from Generate import write_png


STAGES = {"prior": "面积初始化", "fit": "透射率拟合", "refined": "加强整段监督"}
RENDERERS = {"": "Lattice", "macro-": "Macrofacet"}
MAIN = ("pt", "refined", "macro-refined")


def measure(reference, capture):
    ref_rgb, ref_first = reference
    rgb, first = capture
    red, green, trans = np.abs(first - ref_first).mean(axis=(0, 1))
    opaque = ref_first[..., 2] <= .05
    return dict(rgb_rmse=float(np.sqrt(np.mean((rgb - ref_rgb)**2))),
                red_mae=float(red), green_mae=float(green), t_mae=float(trans),
                mean_first=first.mean(axis=(0, 1)).tolist(), opaque_pixels=int(opaque.sum()),
                opaque_t=float(first[opaque, 2].mean()) if opaque.any() else None)


def compare(folder, n):
    captures = {key: read_capture(folder, key, n) for key in MAIN}
    for stage in ("prior", "fit"):
        if (folder/f"macro-{stage}.npy").is_file():
            for prefix in RENDERERS:
                captures[prefix+stage] = read_capture(folder, prefix+stage, n)
    scores = {key: measure(captures["pt"], pair) for key, pair in captures.items()}
    if (folder/"macro32-refined.npy").is_file():
        fine = read_capture(folder, "macro32-refined", n)
        pair = captures["macro-refined"]
        scores["integration"] = dict(
            t_mae=float(np.abs(fine[1][..., 2]-pair[1][..., 2]).mean()),
            rgb_rmse=float(np.sqrt(np.mean((fine[0]-pair[0])**2))),
        )
    images, visibility = [], []
    for key in MAIN:
        rgb, first = captures[key]
        images.append(display(rgb))
        gray = np.rint(first[..., 2].clip(0, 1)*255).astype(np.uint8)
        zoom = gray.repeat(SIDE//n, 0).repeat(SIDE//n, 1)
        visibility.append(np.repeat(zoom[..., None], 3, axis=2))
    return scores, images, visibility


def table(headings, rows):
    head = "".join(f"<th>{v}</th>" for v in headings)
    data = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{data}</tbody></table></div>'


def report(scores, work):
    labels = '<div class="labels"><b>网格 PT</b><b>Lattice</b><b>Macrofacet</b></div>'
    metrics, other, leakage, previews, checks = [], [], [], [], []
    headings = ("图像", "渲染器", "RGB RMSE", "透射率 MAE", "首碰红板 MAE", "首碰绿板 MAE")
    for n, level in scores.items():
        size = f"{n}×{n}"
        if "integration" in level:
            diff = level["integration"]
            checks.append([size, f"{diff['t_mae']:.6f}", f"{diff['rgb_rmse']:.6f}"])
        for stage, label in STAGES.items():
            if stage not in level:
                continue
            for prefix, renderer in RENDERERS.items():
                row = level[prefix+stage]
                values = [f"{row[k]:.5f}" for k in ("rgb_rmse", "t_mae", "red_mae", "green_mae")]
                if stage == "refined":
                    metrics.append([size, renderer, *values])
                else:
                    other.append([label, size, renderer, *values])
        rates = [level[key]["opaque_t"] for key in MAIN]
        leakage.append([size, level["pt"]["opaque_pixels"],
                        *["—" if v is None else f"{v:.2%}" for v in rates]])
        paths = {label: f"{n}/{prefix}refined-512px.png" for prefix, label in RENDERERS.items()}
        if all((work/path).is_file() for path in paths.values()):
            for label, path in paths.items():
                title = f"{n} 档 · {label}"
                previews.append(f'<a href="../{path}">{title}<img src="../{path}" alt="{title}"></a>')
    extra = ""
    if previews:
        extra += '<h2>在 512×512 图像中检查格子与阴影</h2><p>两列分别采用 Lattice 和 Macrofacet。每张图都在 512×512 上重新追踪，点击可打开原图。</p><div class="pairs">' + "".join(previews) + "</div>"
    if checks:
        extra += "<h2>积分步长检查</h2><p>沿同一体素内的射线段，将 Macrofacet 的中点积分从 16 段加密到 32 段。比较相同随机种子的两次渲染，差值包含蒙特卡洛噪声。</p>"
        extra += table(("图像", "两次透射率 MAE", "两次 RGB RMSE"), checks)
    if other:
        extra += "<h2>较早拟合阶段的误差</h2>" + table(("阶段", *headings), other)
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Checkerboards · Lattice 与 Macrofacet</title>
<style>
*{{box-sizing:border-box}}body{{max-width:1160px;margin:auto;padding:3vw;color:#182f35;background:#f7f9fa;
font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}}h1,h2{{line-height:1.35;margin:1.4em 0 .5em}}
h1{{font-size:clamp(23px,3vw,34px);margin-top:0}}h2{{font-size:21px}}a{{color:#07665c}}p,nav{{font-size:14px;color:#415b62}}
nav{{display:flex;gap:18px}}.labels,.pairs{{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;margin:16px 0 6px}}
.labels b:last-child{{color:#07665c}}.pairs{{grid-template-columns:repeat(2,1fr);gap:12px}}.pairs img{{margin-top:6px}}
img{{width:100%;height:auto;display:block;border:1px solid #dbe5e6}}.grid{{image-rendering:pixelated}}
.scroll{{overflow:auto;margin:14px 0}}table{{width:100%;border-collapse:collapse;white-space:nowrap;background:white;
font-size:14px;font-variant-numeric:tabular-nums;text-align:right}}th,td{{padding:10px 14px;border-bottom:1px solid #dbe5e6}}
th{{background:#203f47;color:white;font-weight:500}}th:first-child,td:first-child{{text-align:left}}
tbody tr:nth-child(even){{background:#e7f3ef}}
</style><main>
<h1>Checkerboards · Lattice 与 Macrofacet</h1>
<p>两个渲染器共用为 Lattice 拟合的 GPIS 均值、振幅、相关长度和体素材质。Macrofacet 使用局部统计量计算消光，未单独重新拟合。主图取加强整段透射率监督后的场。两种方法都使用 Lambert 漫反射和帐篷滤波。</p>
<nav><a href="comparison.png">渲染对比图</a><a href="transmittance.png">透射率图</a><a href="metrics.json">指标 JSON</a></nav>
<p>上排为 16 档与 16×16 图像，下排为 64 档与 64×64 图像。显示时将线性亮度裁剪到 [0, 1]，编码为 sRGB 后用最近邻放大。</p>
{labels}<img class="grid" src="comparison.png" alt="两种渲染器与网格路径追踪对比">
<h2>相对网格 PT 的逐像素误差</h2>
{table(headings, metrics)}
<p>RGB 均方根误差使用未裁剪的线性亮度。其余三列为平均绝对误差。PT 直接统计首碰红板和绿板的概率，两个 GPIS 渲染器按首碰体素中的材质混合权重估计。</p>
<h2>遮挡区域的透射率</h2>
<p>透射率为射线未击中任何棋盘的概率，包括抵达地面的射线。灰度从完全遮挡的黑色线性过渡到完全透射的白色。</p>
{labels}<img class="grid" src="transmittance.png" alt="相机射线透射率">
<p>下表只在网格 PT 透射率不超过 5% 的像素上，比较三种方法的平均透射率。</p>
{table(("图像", "像素数", "网格 PT", "Lattice", "Macrofacet"), leakage)}
{extra}</main></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=DEFAULT)
    work = p.parse_args().work
    dest = work/"macrofacet"
    dest.mkdir(exist_ok=True)
    scores = {}
    gap = 8
    canvas = np.full((2*SIDE+gap, 3*SIDE+2*gap, 3), (219, 228, 229), dtype=np.uint8)
    transmission = canvas.copy()
    for i, n in enumerate(SIZES):
        scores[n], images, views = compare(work/str(n), n)
        for j, (image, view) in enumerate(zip(images, views)):
            y, x = i*(SIDE+gap), j*(SIDE+gap)
            canvas[y:y+SIDE, x:x+SIDE] = image
            transmission[y:y+SIDE, x:x+SIDE] = view
    for name, data in (("comparison", canvas), ("transmittance", transmission)):
        write_png(dest/(name+".png"), data.shape[1], data.shape[0], data.tobytes())
    (dest/"metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf8")
    (dest/"report.html").write_text(report(scores, work), encoding="utf8")
    print(dest/"report.html")


if __name__ == "__main__":
    main()
