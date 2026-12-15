"""Compare matched single- and two-scale fits on triangle-baked perforated plates.

Run with Falcor's Python bindings. The original OBJ has a solid rear plate.
The aligned variant duplicates the front triangles and uses the rear UV patch
so paths through both holes can be measured away from the outer silhouette.
Use --acf-range-cells 8 to compare the local fit with a second bake
including long-distance residual pairs, on the same camera samples.
"""
import argparse
import json
from pathlib import Path
import shutil

import falcor as f
import numpy as np

from SubpixelReference import _mesh, ray_z
from ValidateMaterial import MESH, ROOT, SCENE, write_image
from ValidateSubpixel import SPLIT


MODES = {"Fine": ("fine", False), "Mean": ("meanOnly", False),
         "Single": ("filtered", False), "Multi": ("filtered", True), "Long": ("filtered", True)}
SEED = 45157
BATCHES = 8
FOCAL = 1000.
CAMERA_Z = 100.
FRAME_HEIGHT = 24.
ROI_HALF_WIDTH = .85
KEYS = ("albedo", "rear", "through")


def aligned_mesh(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("Albedo.png", "PerforatedLayers.mtl"):
        shutil.copyfile(SCENE / name, folder / name)
    xyz, faces = _mesh()[:2]
    front = xyz[:, 2] > 0.
    triangles = faces[front[faces].all(axis=1)]
    triangles = np.cumsum(front)[triangles]  # one-based OBJ indices
    vertices = xyz[front]
    gap = vertices[:, 2].max() - xyz[~front, 2].max()
    lines = ["mtllib PerforatedLayers.mtl", "o Aligned"]
    for layer in (0, 1):
        for x, y, z in vertices:
            lines.append(f"v {x} {y} {z - layer * gap:.12g}")
    lines.extend(line for line in MESH.read_text().splitlines() if line.startswith("vt "))
    lines.extend(["usemtl Plates", "s off"])
    for layer in (0, 1):
        for tri in triangles + layer * len(vertices):
            lines.append("f " + " ".join(f"{v}/{i + 3*layer}" for i, v in enumerate(tri, 1)))
    mesh = folder / "Aligned.obj"
    mesh.write_text("\n".join(lines) + "\n", encoding="ascii")
    return mesh


def bake(mesh, asset, args, range_cells=0, split_limit=.99):
    # Both layers are constant-colored. Keep the same material grid on both LODs.
    spacing = f.bake_mesh_sdf(mesh, asset, args.fine, fit_lod=True, coarse_resolution=args.coarse,
                              fine_amplitude=args.sigma, fine_correlation_length=args.ell,
                              material=True, material_resolution=16, coarse_material_resolution=16,
                              material_layer_axis="xyz", samples_per_cell=128,
                              moment_fit=args.moment_fit, multiscale_acf=True, acf_range_cells=range_cells,
                              acf_split_limit=split_limit)
    stats = dict(f.read_mesh_acf_stats(asset))
    if stats.get("RangeCells", 0) != range_cells:
        raise ValueError(f"Expected an ACF range of {range_cells} coarse cells in {asset}")
    # With the added long-range objective, local training error alone may go up.
    if (stats["SplitLimit"] != float(np.float32(split_limit)) or not 0 <= stats["MaxSplit"] <= stats["SplitLimit"]
            or (not range_cells and stats["MultiRMSE"] > stats["SingleRMSE"])):
        raise ValueError(f"Inconsistent multiscale bake {stats}")
    stats["AxisStride"] = spacing * max(1, int((args.fine - 1) / (4 * (args.coarse - 1)) + .5))
    stats["CellWidth"] = spacing * (args.fine - 1) / (args.coarse - 1)
    print("ACF", stats, flush=True)
    return stats


def capture(app, graph, gp, args, mode, asset):
    lod, multi = MODES[mode]
    props = dict(sdfLOD=lod, multiscaleACF=multi, seed=SEED)
    if mode == "Long":
        props["sdfFile"] = str(asset)
    gp.set_properties(props)
    active = gp.properties
    if Path(active["sdfFile"]).resolve() != asset or active["multiscaleACF"] != multi:
        raise RuntimeError(f"Unexpected asset or multiscaleACF setting for {mode} in {asset}")
    # Read back linear albedo and first distance on the same jittered rays.
    n = args.size
    batch_size = args.samples // BATCHES
    result = np.empty((BATCHES, n, n, len(KEYS)), np.float64)
    rgba = np.empty((batch_size, n, n, 4), np.float32)
    for i in range(BATCHES):
        for frame in rgba:
            app.frame()
            frame[:] = graph.get_output("GPIS.color").to_numpy().reshape(n, n, 4)
        depth = rgba[..., 3]
        hit = depth >= 0.
        if not np.isfinite(rgba).all() or np.any(depth[~hit] != -1.) or not hit.any():
            raise RuntimeError(f"Invalid {mode} first-hit output")
        start = SEED + i * batch_size
        dz = ray_z(n, n, CAMERA_Z, FOCAL, np.arange(start, start + batch_size), FRAME_HEIGHT)
        rear = hit & (CAMERA_Z + depth * dz < SPLIT)
        result[i, ..., 0] = np.where(hit[..., None], rgba[..., :3], 0.).mean(axis=(0, 3), dtype=np.float64)
        result[i, ..., 1] = rear.mean(axis=0)
        result[i, ..., 2] = (~hit).mean(axis=0)
    return result


def mse(delta):
    # Exclude within-batch products to remove the positive Monte Carlo bias
    # in squared error. Retain negative estimates rather than clipping them.
    b = len(delta)
    return ((delta.sum(axis=0)**2 - (delta**2).sum(axis=0)) / (b * (b - 1))).mean(axis=0)


def measure(results, roi):
    cropped = {name: image[:, roi] for name, image in results.items()}
    rows = {}
    for name, image in cropped.items():
        delta = image - cropped["Fine"]
        rmse = np.sqrt((delta.mean(axis=0)**2).mean(axis=0))
        albedo, rear, through = image.mean(axis=(0, 1))
        rows[name] = dict(mean_albedo=albedo, first_front=1. - rear - through, first_rear=rear,
                          through=through, rmse_vs_fine=dict(zip(KEYS, rmse)),
                          debiased_mse_vs_fine=dict(zip(KEYS, mse(delta))))

    def compare(new, base):
        def change(idx):
            return (mse(cropped[new][idx] - cropped["Fine"][idx])
                    - mse(cropped[base][idx] - cropped["Fine"][idx]))

        # Paired leave-one-batch-out error for the change in MSE.
        indices = np.arange(BATCHES)
        estimates = np.array([change(indices != i) for i in indices])
        se = estimates.std(axis=0) * np.sqrt(BATCHES - 1)
        return dict(zip(KEYS, change(indices))), dict(zip(KEYS, se))

    diff, se = compare("Multi", "Single")
    metrics = dict(modes=rows, multi_minus_single_mse=diff, paired_jackknife_se=se)
    if "Long" in results:
        diff, se = compare("Long", "Multi")
        change = (cropped["Long"] - cropped["Multi"]).mean(axis=1)
        metrics.update(long_minus_multi_mse=diff, long_paired_jackknife_se=se,
                       long_minus_multi_mean=dict(zip(KEYS, change.mean(axis=0))),
                       long_paired_mean_se=dict(zip(KEYS, change.std(axis=0, ddof=1) / np.sqrt(BATCHES))))
    return metrics


def range_panel(local, long):
    limit = long["RangeCells"] * long["CellWidth"]
    html = [f'<h3>长距离点对</h3><p>另烘焙一份双尺度场。搜索半径为 {int(long["RangeCells"])} 个粗体素'
            f'（{limit:.5g} 个世界单位），有 {int(long["ChangedNodes"]):,} 个节点的 β 发生变化。'
            '沿坐标轴采样，在同一片区域内留出部分射线用于验证。</p>']
    if local["Spacing"] != long["Spacing"]:
        html.append(f'<p class="warning">格距从 {local["Spacing"]:.6g} 变为 {long["Spacing"]:.6g}。'
                    '渲染差异同时包含格距变化的影响。</p>')
    else:
        html.append(f'<p>两份 VDB 的沿线格距均为 {local["Spacing"]:.6g}。</p>')
    html.append('<div class="scroll"><table><tr><th>点对</th><th>训练数</th><th>验证数</th>'
                '<th>最大距离</th><th>训练 RMSE</th><th>验证 RMSE</th></tr>')
    for key, label in (("Voxel", "跨体素"), ("Surface", "跨表面")):
        train = int(long[key + "Pairs"])
        val = int(long[key + "ValidationPairs"])
        distance = f'{long[key + "MaxDistance"]:.5g}' if train + val else "—"
        html.append(f"<tr><th>{label}</th><td>{train:,}</td><td>{val:,}</td><td>{distance}</td>")
        for prefix, count in ((key, train), (key + "Validation", val)):
            values = (f'{long[prefix + "LocalRMSE"]:.5f} → {long[prefix + "LongRMSE"]:.5f}'
                      if count else "无有效点对")
            html.append(f"<td>{values}</td>")
        html.append("</tr>")
    html.append("</table></div><p>这里的箭头从局部双尺度指向加入长距离点对后的双尺度。")
    if local["Nodes"] and long["Nodes"]:
        html.append(f'局部距离的训练 RMSE 为 {local["MultiRMSE"]:.5f} → {long["MultiRMSE"]:.5f}。')
    if local["ValidationPairs"] and long["ValidationPairs"]:
        html.append(f'局部留出距离的 RMSE 为 {local["ValidationMultiRMSE"]:.5f} → {long["ValidationMultiRMSE"]:.5f}。')
    html.append("</p>")
    return "".join(html)


def panels(out, rear, results, metrics):
    title = "原始网格，实心后板" if rear == "solid" else "双层对齐孔，复制前板网格"
    labels = {"Fine": "精细场", "Mean": "粗均值", "Single": "单尺度", "Multi": "局部双尺度", "Long": "双尺度＋长距离"}
    acf = metrics["acf"]
    validation = (f'{acf["ValidationSingleRMSE"]:.5f} → {acf["ValidationMultiRMSE"]:.5f}'
                  if acf["ValidationPairs"] else "无有效样本")
    html = [f"<h2>{title}</h2>",
            f'<p>共拟合 {int(acf["Nodes"]):,} 个节点。其中 {int(acf["SplitNodes"]):,} 个使用不同的长短尺度。'
            f'平均 β 为 {acf["MeanSplit"]:.3f}，最大值为 {acf["MaxSplit"]:.3f}，'
            f'搜索上限为 {acf["SplitLimit"]:.4g}。</p>',
            '<div class="fit">',
            f'<div>训练距离的 ACF RMSE<b>{acf["SingleRMSE"]:.5f} → {acf["MultiRMSE"]:.5f}</b></div>',
            f'<div>留出距离的 ACF RMSE<b>{validation}</b></div></div>',
            f'<p>箭头左侧为单尺度，右侧为双尺度。轴向采样步长 s = {acf["AxisStride"]:.5g}。'
            '拟合使用 1、2、4 步的点对，留出 3 步的点对。面对角线每步为 √2 s。'
            '两个统计量来自同一批局部窗口，按点对数量加权。</p>']
    if "long_acf" in metrics:
        html.append(range_panel(acf, metrics["long_acf"]))
    html.extend(['<h3>首碰与可见性</h3><div class="scroll"><table><tr><th>全图</th>',
                 *(f"<th>{labels[mode]}</th>" for mode in results), "</tr>"])
    for i, label in enumerate(("首碰反照率", "首碰后板概率", "全程通过率")):
        html.append(f"<tr><th>{label}</th>")
        for mode, batch in results.items():
            pixels = batch[..., i].mean(axis=0)
            path = out / f"{rear}-{mode}-{KEYS[i]}.png"
            write_image(path, np.repeat(pixels[..., None], 3, axis=2), np.ones_like(pixels, bool))
            html.append(f'<td><img alt="{label} {mode}" src="{path.name}"></td>')
        html.append("</tr>")
    for label, key in (("首碰后板", "first_rear"), ("同时通过", "through")):
        html.append(f"<tr><th>{label}</th>")
        for row in metrics["modes"].values():
            html.append(f"<td>{row[key]:.3%}</td>")
        html.append("</tr>")
    for label, key in zip(("反照率", "后板", "通过率"), KEYS):
        html.append(f"<tr><th>{label} RMSE</th>")
        for row in metrics["modes"].values():
            html.append(f'<td>{row["rmse_vs_fine"][key]:.5f}</td>')
        html.append("</tr>")
    html.append("</table></div>")
    if "long_acf" in metrics:
        html.append('<h3>加入长距离点对后的变化</h3>'
                    '<p>各项取新结果减去局部双尺度。MSE 已校正采样噪声，负差值表示更接近精细场。'
                    '均值的标准误按 8 个配对批次计算，MSE 差值的标准误用逐批留一法估计。</p>'
                    '<div class="scroll"><table><tr><th>指标</th><th>均值变化 ± 标准误</th><th>MSE 变化 ± 标准误</th></tr>')
        for label, key in zip(("反照率", "首碰后板", "同时通过"), KEYS):
            avg = metrics["long_minus_multi_mean"][key]
            avg_se = metrics["long_paired_mean_se"][key]
            diff = metrics["long_minus_multi_mse"][key]
            se = metrics["long_paired_jackknife_se"][key]
            html.append(f"<tr><th>{label}</th><td>{avg:+.4g} ± {avg_se:.3g}</td>"
                        f"<td>{diff:+.4g} ± {se:.3g}</td></tr>")
        html.append("</table></div>")
    html.append("<details><summary>校正采样噪声后，局部双尺度与单尺度的 MSE 差值</summary>"
                "<p>负值表示局部双尺度更接近精细场。± 后为 8 批配对样本的 jackknife 标准误。</p>")
    for label, key in zip(("反照率", "后板", "通过率"), KEYS):
        diff = metrics["multi_minus_single_mse"][key]
        se = metrics["paired_jackknife_se"][key]
        html.append(f"<div>{label}　{diff:+.3g} ± {se:.3g}</div>")
    html.append("</details>")
    return "".join(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--acf-range-cells", type=int, default=0,
                        help="Max pair distance in coarse cells. Zero runs the original local comparison.")
    parser.add_argument("--acf-split-limit", type=float, default=.99,
                        help="Maximum fitted beta, 0 to 0.99. Use 0.84 to reproduce the previous search.")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--fine", type=int, default=129)
    parser.add_argument("--coarse", type=int, default=17)
    parser.add_argument("--sigma", type=float, default=.002)
    parser.add_argument("--ell", type=float, default=.045)
    parser.add_argument("--moment-fit", choices=("surface", "gradient"), default="surface")
    parser.add_argument("--rear", choices=("both", "solid", "aligned"), default="both")
    args = parser.parse_args()
    if args.samples < BATCHES or args.samples % BATCHES or args.size < 8:
        parser.error(f"Use a positive multiple of {BATCHES} samples and size >= 8.")
    if args.acf_range_cells and not 2 <= args.acf_range_cells <= 64:
        parser.error("--acf-range-cells must be zero or an integer from 2 to 64.")
    if not 0. <= args.acf_split_limit <= .99:
        parser.error("--acf-split-limit must be between 0 and 0.99.")
    default_folder = "long-range-acf" if args.acf_range_cells else "multiscale-acf"
    out = (args.output or ROOT / "build/PerforatedLayers" / default_folder).resolve()
    out.mkdir(parents=True, exist_ok=True)
    axis = (np.arange(args.size) + .5 - .5 * args.size) * CAMERA_Z * FRAME_HEIGHT / (FOCAL * args.size)
    center = np.abs(axis) <= ROI_HALF_WIDTH
    roi = center[:, None] & center[None, :]
    report = dict(settings={k: v for k, v in vars(args).items() if k != "output"}, seed=SEED, batches=BATCHES,
                  roi_half_width_at_z0=ROI_HALF_WIDTH, roi_pixels=int(roi.sum()), depth_split_z=SPLIT,
                  reference="Fine SDF with GP prior. First-hit albedo averaged over RGB in linear space. Misses are black.",
                  cases={})
    html = ["""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>几何 ACF 对比</title>
<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1060px;margin:3em auto;color:#193043;padding:0 1em}
.scroll{overflow-x:auto}table{width:100%;min-width:670px;table-layout:fixed;border-collapse:collapse;font-variant-numeric:tabular-nums}
.warning{color:#984511;font-weight:bold}
th,td{padding:5px;text-align:center;border-bottom:1px solid #d4dce2}img{width:100%;image-rendering:pixelated}
h2{margin-top:2em}p{color:#47596a}.fit{display:flex;gap:1em;flex-wrap:wrap}
.fit div{background:#ebf6f5;padding:1em;flex:1;border-radius:.5em;color:#186265}
b{display:block;font-size:1.5em;font-variant-numeric:tabular-nums}
summary{cursor:pointer;color:#186265}details{margin-top:1em}th{background:#f5f8fa}
@media(max-width:640px){td,th{font-size:12px;padding:2px}}
</style><h1>双层板的几何 ACF 拟合</h1>""",
            f"<p>{args.fine}³ → {args.coarse}³ 节点，{args.size} × {args.size}，{args.samples} spp。"
            f"精细场 σ = {args.sigma}，ℓ = {args.ell}，拟合模式为 {args.moment_fit}。"
            "单尺度和局部双尺度读取同一份烘焙文件。各组共用相机采样和材质设置。</p>",
            "<p>图像显示完整画面，反照率未计光照。表中统计仅覆盖投影到 z = 0 时像素中心横纵坐标均在 ±0.85 内的区域。"
            "按两板中间平面区分首碰层。RMSE 以精细 GPIS 为参考，含采样噪声。"
            '<a href="metrics.json">原始指标</a>另列校正采样噪声后的 MSE 及配对变化的标准误。</p>']
    app = f.Testbed(width=args.size, height=args.size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE / "PerforatedLayers.pyscene")
    app.scene.camera.aspectRatio = 1.
    for rear in (("solid", "aligned") if args.rear == "both" else (args.rear,)):
        asset = out / f"{rear}.vdb"
        print("Baking", asset, flush=True)
        mesh = MESH if rear == "solid" else aligned_mesh(out / "aligned-mesh")
        acf = bake(mesh, asset, args, split_limit=args.acf_split_limit)
        if args.acf_range_cells:
            long_asset = out / f"{rear}-long.vdb"
            print("Baking", long_asset, flush=True)
            long_acf = bake(mesh, long_asset, args, args.acf_range_cells, args.acf_split_limit)
        graph = app.create_render_graph("Multiscale_" + rear)
        gp = graph.create_pass("GPIS", "LatticeGPISPass", dict(
            sdfFile=str(asset), sdfLOD="fine", sdfDirectionalKernel=True, sdfGroundEnabled=False,
            sdfMaterialMode="coupled", sdfPrimaryAlbedo=True, sdfPrimaryDistance=True))
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        results = {}
        for mode in MODES:
            if mode == "Long" and not args.acf_range_cells:
                continue
            print(rear, mode, flush=True)
            results[mode] = capture(app, graph, gp, args, mode, long_asset if mode == "Long" else asset)
        metrics = measure(results, roi)
        metrics["acf"] = acf
        if args.acf_range_cells:
            metrics["long_acf"] = long_acf
        report["cases"][rear] = metrics
        html.append(panels(out, rear, results, metrics))
        (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        (out / "report.html").write_text("\n".join(html) + "</html>", encoding="utf-8")
    print(out / "report.html")


if __name__ == "__main__":
    main()
