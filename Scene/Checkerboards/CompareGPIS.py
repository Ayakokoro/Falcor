"""Compare the two Checkerboards GPIS levels with matched mesh PT captures."""
import argparse
import json
from pathlib import Path

import numpy as np

from Generate import write_png


DEFAULT = Path(__file__).resolve().parents[2] / "build/Checkerboards/gpis"
METHODS = {"pt": "网格 PT", "prior": "初始 GPIS", "fit": "透射率拟合", "refined": "加强整段监督"}
SIZES = (16, 64)
SIDE = 384


def read_capture(folder, method, n):
    def read(name):
        path = folder / name
        image = np.load(path).astype(np.float64)
        if image.shape != (n, n, 3) or not np.isfinite(image).all():
            raise ValueError(f"Expected a finite {n} × {n} RGB array in {path}")
        return image

    rgb = read(f"{method}.npy")
    first = read(f"{method}-first.npy")
    if first.min() < -1e-4 or not np.allclose(first.sum(axis=-1), 1, atol=1e-4):
        raise ValueError(f"Invalid first-hit probabilities in {folder}/{method}-first.npy")
    return rgb, first


def display(rgb):
    linear = np.clip(rgb, 0, 1)
    srgb = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4) - .055)
    pixels = np.rint(255*srgb).astype(np.uint8)
    scale = SIDE // len(pixels)
    return pixels.repeat(scale, 0).repeat(scale, 1)


def compare(folder, n):
    images = {key: read_capture(folder, key, n) for key in METHODS}
    ref_rgb, ref_first = images["pt"]
    scores = {}
    opaque = ref_first[..., 2] <= .05
    for key, (rgb, first) in images.items():
        red, green, trans = np.abs(first - ref_first).mean(axis=(0, 1))
        scores[key] = dict(rgb_rmse=float(np.sqrt(np.mean((rgb - ref_rgb)**2))),
                           red_mae=float(red), green_mae=float(green), t_mae=float(trans),
                           mean_first=first.mean(axis=(0, 1)).tolist(),
                           opaque_pixels=int(opaque.sum()), opaque_t=float(first[opaque, 2].mean()))
    training = folder / "fit/fit.json"
    if training.exists():
        info = json.loads(training.read_text(encoding="utf8"))
        label = info["selected"]
        stats = info["stats"]
        scores["holdout"] = dict(train=info["train"], validation=info["validation"],
                                 selected=label, prior=stats["prior"]["weighted_score"],
                                 fit=stats[label]["weighted_score"])
        extra = json.loads((folder/"refined/refinement.json").read_text())
        scores["holdout"]["refined"] = extra["stats"][str(extra["selected"])]["weighted_score"]
    visibility = []
    for _, events in images.values():
        # Linear grayscale so the intensity directly shows the probability.
        gray = np.rint(events[..., 2]*255).astype(np.uint8)
        zoom = gray.repeat(SIDE//n, 0).repeat(SIDE//n, 1)
        visibility.append(np.repeat(zoom[..., None], 3, axis=2))
    return scores, [display(rgb) for rgb, _ in images.values()], visibility


def report(scores, work):
    rows, holdout, coverage = [], [], []
    for n, level in scores.items():
        coverage.append(f"<tr><td>{n}×{n}</td><td>{level['pt']['opaque_pixels']}</td>" +
                        "".join(f"<td>{level[key]['opaque_t']:.2%}</td>" for key in METHODS) + "</tr>")
        for key in ("prior", "fit", "refined"):
            values = "".join(f"<td>{level[key][m]:.5f}</td>"
                             for m in ("rgb_rmse", "t_mae", "red_mae", "green_mae"))
            rows.append(f"<tr><td>{n}×{n}</td><td>{METHODS[key]}</td>{values}</tr>")
        if "holdout" in level:
            h = level["holdout"]
            holdout.append(f"<tr><td>{n}×{n}</td><td>{h['train']:,}</td><td>{h['validation']:,}</td>"
                           f"<td>{h['prior']:.5f}</td><td>{h['fit']:.5f}</td>"
                           f"<td>{h['refined']:.5f}</td></tr>")
    validation = ""
    if holdout:
        validation = f"""
        <h2>局部射线验证</h2>
        <div class="scroll"><table><thead><tr><th>分辨率</th><th>训练射线</th><th>验证射线</th>
        <th>初始</th><th>透射率拟合</th><th>加强整段监督</th></tr></thead><tbody>{''.join(holdout)}</tbody></table></div>
        <p>每个活跃节点留出一条验证射线，用于选择拟合阶段。表内统一报告前半段、后半段和整段透射率的加权 Brier 分数，权重为 ¼、¼、½。分数越低越好。第二阶段在第一阶段基础上继续优化，训练权重改为 0.05、0.05、0.90。两阶段都只更新均值和振幅，不使用相机图像。</p>"""
    labels = "".join(f"<b>{label}</b>" for label in METHODS.values())
    previews = {"../pt-1024-1024spp.png": "网格 PT · 1024²",
                "16/refined-512px.png": "16 档 · 512²", "64/refined-512px.png": "64 档 · 512²"}
    detail = ""
    if all((work/path).is_file() for path in previews):
        tiles = "".join(f'<a href="{path}">{name}<img src="{path}" alt="{name}"></a>'
                        for path, name in previews.items())
        detail = f"""
        <h2>同一个粗场在更高图像分辨率下的表现</h2>
        <p>两档加强整段监督的场在 512×512 上重新追踪，每像素 256 个样本。16 档的格子边缘模糊，64 档的实格和阴影内仍可见条纹。点击查看原图。左侧沿用 1024×1024 的网格 PT，三张预览只用于检查细节。</p>
        <div class="detail">{tiles}</div>"""
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Checkerboards · GPIS 透射率拟合</title>
<style>
*{{box-sizing:border-box}}body{{margin:auto;max-width:1140px;padding:4vw 3vw;color:#172f35;background:#f6f8f8;
font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}}h1,h2{{line-height:1.3;letter-spacing:-.02em}}
h1{{font-size:clamp(22px,3vw,36px);margin:0}}h2{{font-size:21px;margin:30px 0 12px}}
p{{color:#425e65;font-size:14px;margin:10px 0}}a{{color:#086456}}nav{{display:flex;gap:18px;font-size:14px}}
.labels{{display:grid;grid-template-columns:repeat(4,1fr);text-align:center;margin:22px 0 8px;font-size:clamp(11px,1.5vw,16px)}}
.detail{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;text-align:center}}
.detail img{{image-rendering:auto;margin-top:8px}}
img{{width:100%;height:auto;display:block;image-rendering:pixelated;border:1px solid #dae4e4}}
.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;white-space:nowrap;
font-variant-numeric:tabular-nums;font-size:14px;text-align:right}}th,td{{padding:10px 14px;border-bottom:1px solid #dce6e6}}
th{{background:#203f47;color:white;font-weight:500}}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
tbody tr:nth-child(even){{background:#e7f3ef}}.labels b:last-child{{color:#086456}}
</style><main>
<h1>Checkerboards · GPIS 透射率拟合</h1>
<p>上排 16×16，下排 64×64。场景最长边分别划分为 16 和 64 个体素，另加每侧 3 格空白。各列使用相同的帐篷滤波，显示时裁剪到 [0, 1] 并编码为 sRGB，再用最近邻放大。</p>
<nav><a href="comparison.png">打开对比图</a><a href="metrics.json">查看原始指标</a></nav>
<div class="labels">{labels}</div>
<img alt="网格 PT、初始 GPIS 和两阶段拟合在两个分辨率下的渲染" src="comparison.png">
<h2>与网格 PT 的逐像素误差</h2>
<div class="scroll"><table><thead><tr><th>分辨率</th><th>方法</th><th>RGB RMSE</th>
<th>透射率 MAE</th><th>首碰红板 MAE</th><th>首碰绿板 MAE</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>RGB 误差用未裁剪的线性亮度计算。透射率指射线未击中任一棋盘的概率，包括抵达地面的射线。
PT 直接统计首碰棋盘，GPIS 按命中体素的材质混合权重估计红、绿首碰概率。四项误差均越低越好。</p>
<h2>遮挡区漏光</h2>
<p>黑色为完全遮挡，白色为完全透射。表中只统计网格 PT 透射率不超过 5% 的像素，比较这个区域内的平均透射率。</p>
<div class="labels">{labels}</div>
<img alt="四种方法沿相机射线的透射率" src="transmittance.png">
<div class="scroll"><table><thead><tr><th>分辨率</th><th>像素数</th><th>网格 PT</th><th>初始 GPIS</th><th>透射率拟合</th><th>加强整段监督</th></tr></thead><tbody>{''.join(coverage)}</tbody></table></div>
{validation}
{detail}
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT)
    work = parser.parse_args().work
    scores = {}
    gap = 8
    canvas = np.full((2*SIDE+gap, 4*SIDE+3*gap, 3), (219, 228, 229), dtype=np.uint8)
    transmittance = canvas.copy()
    for row, n in enumerate(SIZES):
        scores[n], images, views = compare(work / str(n), n)
        y = row * (SIDE + gap)
        for col, image in enumerate(images):
            x = col * (SIDE + gap)
            canvas[y:y+SIDE, x:x+SIDE] = image
            transmittance[y:y+SIDE, x:x+SIDE] = views[col]
    write_png(work / "comparison.png", canvas.shape[1], canvas.shape[0], canvas.tobytes())
    write_png(work / "transmittance.png", canvas.shape[1], canvas.shape[0], transmittance.tobytes())
    (work / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf8")
    (work / "report.html").write_text(report(scores, work), encoding="utf8")
    print(work / "report.html")


if __name__ == "__main__":
    main()
