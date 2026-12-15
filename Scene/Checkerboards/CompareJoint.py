"""Compare identical Checkerboards GPIS fields under Lattice and Macrofacet.

    python -B Scene/Checkerboards/CompareJoint.py --size 16 64 --variant refined joint signed
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from CompareGPIS import DEFAULT, SIDE, SIZES, display, read_capture
from CompareMacrofacet import RENDERERS, measure, table
from Generate import BOARDS, write_png


STAGES = {"refined": "A · 原拟合", "joint": "B · 联合监督", "signed": "C · 带符号共享分量"}
PROBES = {16: (7, 4), 64: (29, 44)}
THRESHOLD = .05
LOG_SAMPLES = 13
LOG_PROBE = 19


def footprint(n, x, y, power, seed):
    """Trace both boards separately, even when the near one is opaque."""
    # Match Checkerboards.pyscene and RenderPT.filtered_reference, y down.
    eye = np.array([-2.28966, 1.61213, 3.45445])
    fwd = np.array([0., .92085, 0.]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    # Inverse CDF of the separable tent on [-1, 1]^2.
    uv = 2*qmc.Sobol(2, scramble=True, seed=seed).random_base2(power) - 1.
    du, dv = (np.sign(uv)*(1. - np.sqrt(1. - np.abs(uv)))).T
    focal = n*28.97056/24.
    step = max(1, 131072//len(uv))
    values = []
    for i in range(0, x.size, step):
        u = (x[i:i+step, None] + du - .5*(n-1))/focal
        v = (y[i:i+step, None] + dv - .5*(n-1))/focal
        dx, dy, dz = (a + b*u + c*v for a, b, c in zip(fwd, right, down))
        hits = {}
        for name, count, (cx, cy, cz), side, (nx, _, nz) in BOARDS:
            t = ((cx-eye[0])*nx + (cz-eye[2])*nz)/(dx*nx + dz*nz)
            s = ((eye[0]-cx+t*dx)*nz - (eye[2]-cz+t*dz)*nx)/(nx*nx+nz*nz)
            height = eye[1] + t*dy
            col = np.floor(count*(s/side + .5))
            row = np.floor(count*(height-cy)/side)
            # Red tiles end at y=0. No geometry behind the receiver contributes.
            solid = ((t > 0.) & (height >= 0.) & (col >= 0.) & (col < count) &
                     (row >= 0.) & (row < count) & (((row+col).astype(np.int32) & 1) == 0))
            hits[name] = np.where(solid, t, np.inf)
        r, g = hits["Red"], hits["Green"]
        # The planes intersect, so their front/back order can change within a pixel.
        values.append(np.column_stack([v.mean(axis=1) for v in (
            np.isinf(r), np.isinf(g), np.isinf(np.minimum(r, g)), r < g, g < r)]))
    return np.concatenate(values)


def geometric_reference(n):
    y, x = np.indices((n, n)).reshape(2, -1)
    # Independent Sobol scrambles give a repeatability check on the reference.
    a, b = (footprint(n, x, y, LOG_SAMPLES, seed) for seed in (8287, 8951))
    means = ((a+b)*.5).reshape(n, n, 5)
    px, py = PROBES[n]
    means[py, px] = footprint(n, np.array([px]), np.array([py]), LOG_PROBE, 9379)[0]
    red, green, both, first_red, first_green = np.moveaxis(means, 2, 0)
    np.testing.assert_allclose(first_red + first_green + both, 1.)
    covariance = both - red*green
    masks = {"positive": covariance >= THRESHOLD, "negative": covariance <= -THRESHOLD}
    probe = dict(x=px, y=py, red=red[py, px], green=green[py, px],
                 product=(red*green)[py, px], covariance=covariance[py, px], t=both[py, px])
    info = dict(probe=probe, scramble_t_mae=float(np.abs(a[:, 2]-b[:, 2]).mean()),
                masks={k: dict(pixels=int(m.sum()), mean_t=both[m].mean() if m.any() else None)
                       for k, m in masks.items()})
    return both, masks, info


def compare(folder, n, variants):
    keys = ["pt"] + [prefix+variant for variant in variants for prefix in RENDERERS]
    captures = {key: read_capture(folder, key, n) for key in keys}
    t, masks, info = geometric_reference(n)
    timing = folder/"timings.json"
    if timing.exists():
        info["timings"] = json.loads(timing.read_text(encoding="utf8"))
    test = folder/"joint-test.json"
    if test.exists():
        info["independent_beams"] = json.loads(test.read_text(encoding="utf8"))
    decomposition = folder/"joint-decomposition.json"
    if decomposition.exists():
        info["decomposition"] = json.loads(decomposition.read_text(encoding="utf8"))
    repeats = folder/"joint-camera.npz"
    if repeats.exists() and {"joint", "signed"}.issubset(variants):
        with np.load(repeats) as files:
            info["repeat"] = repeat_summary(files, t, masks, captures["pt"][0])
    info["methods"] = {}
    images = []
    x, y = PROBES[n]
    for key, (rgb, first) in captures.items():
        stats = measure(captures["pt"], (rgb, first))
        error = first[..., 2] - t
        stats.update(t_mesh_mae=float(np.abs(error).mean()), probe_t=first[y, x, 2])
        for label, mask in masks.items():
            stats[label] = dict(t_mae=float(np.abs(error[mask]).mean()) if mask.any() else None,
                                t_bias=float(error[mask].mean()) if mask.any() else None)
        info["methods"][key] = stats
        images.append(display(rgb))
    # Tint only the pixels selected by the mesh, independently of both renderers.
    backdrop = np.repeat((38 + 142*t)[..., None], 3, 2)
    backdrop[masks["negative"]] = [255, 131, 51]
    backdrop[masks["positive"]] = [0, 205, 222]
    zoom = backdrop.astype(np.uint8).repeat(SIDE//n, 0).repeat(SIDE//n, 1)
    return info, images, zoom


def repeat_summary(files, t, masks, pt):
    """Use mean images for MAE and paired leave-one-batch-out estimates for its uncertainty."""
    batches = len(files["joint"])
    result = dict(batches=batches, batch_spp=int(files["spp"]), methods={}, delta={})
    jack = {}
    for prefix in RENDERERS:
        for variant in ("joint", "signed"):
            name = prefix+variant
            data = files[name].astype(np.float64)
            image = data.mean(0)
            error = np.abs(image[..., 3]-t)
            result["methods"][name] = dict(t_mae=error.mean(),
                rgb_rmse=np.sqrt(np.mean((image[..., :3]-pt)**2)),
                **{k: error[mask].mean() if mask.any() else None for k, mask in masks.items()})
            loo = (data[..., 3].sum(0)-data[..., 3])/(batches-1)
            jack[name] = np.abs(loo-t).mean((1, 2))
        diff = jack[prefix+"signed"]-jack[prefix+"joint"]
        result["delta"][RENDERERS[prefix]] = dict(
            mean=result["methods"][prefix+"signed"]["t_mae"]-result["methods"][prefix+"joint"]["t_mae"],
            se=np.std(diff)*np.sqrt(batches-1))
    return result


def precision_report(scores):
    rows = []
    for n, level in scores.items():
        if "repeat" not in level:
            continue
        r = level["repeat"]
        for prefix, name in RENDERERS.items():
            b, c = (r["methods"][prefix+v] for v in ("joint", "signed"))
            delta = r["delta"][name]
            rows.append([n, name, r["batches"]*r["batch_spp"], f"{b['t_mae']:.6f}", f"{c['t_mae']:.6f}",
                         f"{delta['mean']:+.6f} ± {delta['se']:.6f}",
                         *[f"{v['negative']:.5f}" if v['negative'] is not None else "—" for v in (b,c)],
                         f"{b['rgb_rmse']:.5f}", f"{c['rgb_rmse']:.5f}"])
    if not rows:
        return ""
    return ("<h2>更高采样数的重复渲染</h2><p>另取一组随机种子，保留相机、光照和接收平面。T 与几何参考比较，RGB 仍与原网格 PT 比较。"
            "先平均各批图像再计算全图误差。差值为 C 减 B，负值表示 C 的误差较小。± 表示逐批删除的配对 Jackknife 标准误，"
            "仅反映渲染采样波动，不包含参考误差、换视角或重训的变化。</p>" +
            table(("图像边长", "渲染器", "spp", "B · T MAE", "C · T MAE", "T MAE 差 ± SE",
                   "B · 负区 T MAE", "C · 负区 T MAE", "B · RGB RMSE", "C · RGB RMSE"), rows))


def dependence_report(scores, variants):
    rows = []
    for n, level in scores.items():
        if "decomposition" not in level:
            continue
        split = level["decomposition"]
        for variant in variants:
            for code, name in (("lattice", "Lattice"), ("macro", "Macrofacet")):
                k = code+"_"+variant
                if k not in split["metrics"]:
                    continue
                m = split["metrics"][k]
                delta = m["AB_delta_no_latent"]
                rows.append([n, split["beam_count"], STAGES[variant], name,
                             f"{m['footprint_abs']['mean']:.6f}", f"{m['latent_abs']['mean']:.6f}",
                             f"{split.get(k+'_latent_noise_rms', 0):.6f}",
                             f"{delta['mean']:+.6f} ± {delta['se']:.6f}"])
    if not rows:
        return ""
    return ("<h2>跨层相关性来自哪里</h2><p>仅选每条子射线分段处均为空气的测试束。束内不同子射线的两段透射率相互关联，形成空间项。"
            "固定子射线后，前后段事件还可能共享随机变量，形成随机项。表中给出每束先求协方差分量再取绝对值的均值。"
            "绝对值受采样噪声影响偏大，列出对偶样本分半估计的随机项噪声 RMS 供比较。</p>"
            "<p>在每条子射线上保留两段边际，改用其乘积给出联合概率。最后一列显示这一操作引起的 T MAE 变化和配对标准误。"
            "正值表示保留随机相关性更好。Macrofacet 的固定射线透射率由局部消光积分得到，随机项为零。</p>" +
            table(("场", "束数", "拟合", "代理", "|空间项|", "|随机项|", "噪声 RMS", "去掉随机项的 ΔMAE"), rows))


def control_report(control):
    if not control:
        return ""
    rows = []
    for k, label in (("legacy", "原路径"), ("zero", "零相位"), ("same", "同号"), ("opposite", "异号")):
        row = control["cases"][k]
        rows.append([label, f"{row['a']:+.1f}", f"{row['b']:+.1f}", *[
            f"{row[x]:.3%}" for x in ("two_point_limit", "lattice", "macro")]])
    return (f"<h2>双薄层对照 · 隔离共享变量的作用</h2><p>单独构造相距 8h 的两个薄层，"
            f"在 {control['resolution']}²、{control['samples']} spp 下统计整幅图的联合透射率。只翻转后层混合系数的符号时，"
            "各层的均值、方差和局部梯度协方差不变。两点极限按 ¼ + arcsin(a₁a₂)/(2π) 计算，实际渲染沿整段求交。"
            "这个对照检验表示能力，系数由手动指定，与上面从棋盘训练得到的结果分开。</p>" +
            table(("控制组", "前层 a₁", "后层 a₂", "两点极限", "Lattice", "Macrofacet"), rows))


def montage(path, rows):
    gap = 8
    canvas = np.full((len(rows)*(SIDE+gap)-gap, len(rows[0])*(SIDE+gap)-gap, 3),
                     (219, 228, 229), dtype=np.uint8)
    for i, row in enumerate(rows):
        for j, image in enumerate(row):
            y, x = i*(SIDE+gap), j*(SIDE+gap)
            canvas[y:y+SIDE, x:x+SIDE] = image
    write_png(path, canvas.shape[1], canvas.shape[0], canvas.tobytes())


def beam_report(scores, variants):
    rows, paired, counts = [], [], []
    fields = ("AB_mae", "cov_mae", "conditional_mae", "mixed_cov_mae")
    names = ("两段透射率", "协方差", "条件透射率", "强相关子集协方差")
    for n, level in scores.items():
        if "independent_beams" not in level:
            continue
        test = level["independent_beams"]
        metrics = test["metrics"]
        subsets = metrics["lattice_refined"]
        counts.append([n, test["train"], test["test"], test["test_rays"], test["pairs"],
                       subsets.get("conditional_mae", {}).get("n", "—"),
                       subsets.get("mixed_cov_mae", {}).get("n", "—")])
        for variant in variants:
            for model, renderer in (("lattice", "Lattice"), ("macro", "Macrofacet")):
                row = metrics[f"{model}_{variant}"]
                rows.append([n, STAGES[variant], renderer, *[
                    f"{row[k]['mean']:.5f}" if k in row else "—" for k in fields]])
                if variant == "signed" and "joint" in variants:
                    delta = test["paired"][f"{model}_signed_minus_{model}_joint"]
                    paired.append([n, renderer, *[f"{delta[k]['mean']:+.5f} ± {delta[k]['se']:.5f}"
                                                 if k in delta else "—" for k in fields]])
    if not rows:
        return ""
    changes = ""
    if paired:
        changes = ("<h3>加入共享分量后的配对差值</h3>"
                   "<p>同一测试束的绝对误差取 C 减 B，负值表示 C 改善。每格为平均差 ± 一个配对标准误。"
                   "标准误按独立射线束估计，不反映重新训练造成的变化。</p>" +
                   table(("场", "代理", *names), paired))
    return f"""
<h2>独立射线束测试 · 数值代理</h2>
<p>这项测试与上面的 Falcor 图像分开进行。Lattice 使用训练时的一维格点离散极小值和对偶采样，Macrofacet 使用有限差分与消光积分。两者都在同一批未参与拟合的多方向射线束上测试。每束按横向帐篷分布偏移，穿过两块棋盘所在平面，在两平面交点的中间切分为前后两段。</p>
<p>网格为每条子射线提供前段和后段的可见性标签。对每束分别统计通过前段、后段和两段的概率。协方差等于两段同时通过的概率减去前后段通过概率的乘积。条件透射率等于同时通过的概率除以前段通过概率，仅统计参考前段透射率 ≥ 0.125 的测试束。强相关子集按参考协方差绝对值 ≥ 0.05 选取。</p>
{table(("场", "训练束", "测试束", "每测试束子射线", "每射线对偶样本对", "条件子集", "强相关子集"), counts)}
<h3>相对网格的平均绝对误差</h3>
{table(("场", "拟合", "代理", *names), rows)}
{changes}"""


def report(scores, variants, control=None):
    metrics, regions, probes, perf, references = [], [], [], [], []
    columns = ["网格 PT"]
    for v in variants:
        columns.extend(f"{STAGES[v][0]} · {renderer}" for renderer in RENDERERS.values())
    for n, level in scores.items():
        size = f"{n}²"
        p = level["probe"]
        coord = f"{size} · ({p['x']}, {p['y']})"
        times = level.get("timings", {})
        methods = level["methods"]
        references.append([size, level["masks"]["positive"]["pixels"], level["masks"]["negative"]["pixels"],
                           f"{level['scramble_t_mae']:.6f}", f"{methods['pt']['t_mesh_mae']:.6f}"])
        for variant in variants:
            label = STAGES[variant]
            row = [coord, label, f"{p['product']:.2%}", f"{p['t']:.2%}", f"{p['covariance']:+.4f}",
                   f"{methods['pt']['probe_t']:.2%}"]
            for prefix, renderer in RENDERERS.items():
                key = prefix+variant
                s = methods[key]
                metrics.append([size, label, renderer, *[f"{s[k]:.5f}" for k in
                                ("rgb_rmse", "t_mae", "red_mae", "green_mae")]])
                values = []
                for sign in ("positive", "negative"):
                    error, bias = s[sign]["t_mae"], s[sign]["t_bias"]
                    values.extend(["—", "—"] if error is None else [f"{error:.5f}", f"{bias:+.5f}"])
                regions.append([size, label, renderer, *values])
                row.append(f"{s['probe_t']:.2%}")
            probes.append(row)
            timing = times.get("median_ms", {})
            if variant in timing and "macro-"+variant in timing:
                perf.append([size, label, f"{times['width']}²", times["frames"],
                             f"{timing[variant]:.3f}", f"{timing['macro-'+variant]:.3f}"])
    timings = ""
    if perf:
        timings = ("<h2>渲染时间</h2><p>Falcor GPU profiler 的 /GPIS/gpu_time 中位数，1 spp。关闭首碰读回，"
                   "不包含累积和色调映射。计时使用单独的图像分辨率。</p>" +
                   table(("场", "拟合", "图像", "帧数", "Lattice (ms)", "Macrofacet (ms)"), perf))
    labels = "".join(f"<b>{name}</b>" for name in columns)
    levels = "、".join(f"{n}²" for n in scores)
    stages = "　".join(STAGES[v] for v in variants)
    signed = ("<p>在 C 中，Lattice 用 cos φ 加权局部噪声，用 sin φ 加权每条射线共享的高斯变量。"
              "Macrofacet 通过 Q = cos²φ I / ℓ² + ∇φ ∇φᵀ 计算局部梯度统计，影响消光和法线。"
              "它没有沿射线共享随机变量。</p>" if "signed" in variants else "")
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Checkerboards · 联合透射率</title>
<style>
*{{box-sizing:border-box}}body{{max-width:1320px;margin:auto;padding:3vw;color:#182f35;background:#f7f9fa;
font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}}h1,h2{{line-height:1.35;margin:1.4em 0 .5em}}
h1{{font-size:clamp(23px,3vw,34px);margin-top:0}}h2{{font-size:21px}}a{{color:#07665c}}p,nav{{font-size:14px;color:#415b62}}
nav{{display:flex;gap:18px}}.images{{min-width:{len(columns)*120}px}}.labels{{display:grid;
grid-template-columns:repeat({len(columns)},1fr);text-align:center;font-size:14px;margin:8px 0}}
.labels b:nth-child(2n+3){{color:#07665c}}img{{width:100%;display:block;image-rendering:pixelated}}
.masks{{max-width:{len(scores)*280}px;margin:1rem auto}}.scroll{{overflow:auto;margin:14px 0}}
table{{width:100%;border-collapse:collapse;white-space:nowrap;background:white;
font-size:14px;font-variant-numeric:tabular-nums;text-align:right}}th,td{{padding:9px 12px;border-bottom:1px solid #dbe5e6}}
th{{background:#203f47;color:white;font-weight:500}}th:nth-child(-n+2),td:nth-child(-n+2){{text-align:left}}
tbody tr:nth-child(even){{background:#e7f3ef}}
</style><main>
<h1>Checkerboards · 联合透射率</h1>
<p><strong>{stages}</strong></p>
<p>每对渲染共用同一份 GPIS 场和体素材质。Lattice 采样沿线随机几何，Macrofacet 积分局部消光率。两者都使用帐篷滤波。图像从上到下为 {levels}，对应同档网格。显示时裁剪并转为 sRGB，最近邻放大。</p>
{signed}
<nav><a href="comparison.png">渲染对比图</a><a href="masks.png">区域图</a><a href="metrics.json">指标 JSON</a></nav>
<div class="scroll"><div class="images"><div class="labels">{labels}</div>
<img src="comparison.png" alt="同场 Lattice 和 Macrofacet 渲染及网格参考"></div></div>
<h2>全图误差</h2>
<p>以网格 PT 为参考。RGB 使用未裁剪的线性亮度。T 是射线未击中任一棋盘的概率，包括抵达地面的射线。两种 GPIS 渲染器均由首碰体素中的材质混合权重估计首碰红、绿板的概率。误差包含渲染采样噪声。</p>
{table(("图像", "拟合", "渲染器", "RGB RMSE", "T MAE", "首碰红板 MAE", "首碰绿板 MAE"), metrics)}
{precision_report(scores)}
{control_report(control)}
<h2>两层可见性相关性强的区域</h2>
<p>用同一批子射线分别与两块棋盘求交。以通过红板、绿板和两板的比例计算几何参考 C = T<sub>两板</sub> − T<sub>红</sub>T<sub>绿</sub>。青色表示正相关 C ≥ {THRESHOLD}，橙色表示负相关 C ≤ −{THRESHOLD}。从左到右为 {levels}。</p>
<img class="masks" src="masks.png" alt="参考几何上的正负可见性协方差区域">
<p>下表在固定区域内比较穿过两板的透射率与几何参考的差异。偏差为渲染值减去参考值，正值表示透射率偏高。单次首碰图像无法恢复被近层挡住的另一层信息，因此这里不能直接测得各渲染器的协方差误差。</p>
{table(("图像", "拟合", "渲染器", "正区 T MAE", "正区 T 偏差", "负区 T MAE", "负区 T 偏差"), regions)}
<h2>选定的负相关像素</h2>
<p>像素坐标从左上角 (0, 0) 起算。边际乘积假定两板独立。几何 T 使用同一子射线分别求交两板，每个选定像素采样 {2**LOG_PROBE:,} 次。这些像素用于观察局部行为，全图结论以总体指标为准。</p>
{table(("像素", "拟合", "边际乘积", "几何 T", "参考 C", "网格 PT", "Lattice", "Macrofacet"), probes)}
<h2>相机参考精度</h2>
<p>对每个像素用两组独立扰动的 Sobol 子射线，每组 {2**LOG_SAMPLES:,} 条，按帐篷分布采样。各子射线按真实顺序检测实格，保留前层遮挡后的后层测试，并裁掉接收平面以下部分。用两组结果的均值作几何参考，上述选定像素使用加密估计。下表报告两组 T 的平均绝对差，以及网格 PT 相对几何参考的差异。</p>
{table(("图像", "正区像素", "负区像素", "两组 T MAE", "网格 PT 的 T MAE"), references)}
{timings}
{beam_report(scores, variants)}
{dependence_report(scores, variants)}
</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT)
    parser.add_argument("--size", type=int, nargs="+", choices=SIZES, default=SIZES)
    parser.add_argument("--variant", nargs="+", choices=STAGES, default=list(STAGES))
    args = parser.parse_args()
    scores, images, masks = {}, [], []
    for n in args.size:
        scores[n], row, mask = compare(args.work/str(n), n, args.variant)
        images.append(row)
        masks.append(mask)
    dest = args.work/"joint-comparison"
    dest.mkdir(exist_ok=True)
    montage(dest/"comparison.png", images)
    montage(dest/"masks.png", [masks])
    results = dict(threshold=THRESHOLD, samples_per_scramble=2**LOG_SAMPLES,
                   probe_samples=2**LOG_PROBE, levels=scores)
    control = args.work/"signed-layers/metrics.json"
    if control.exists() and "signed" in args.variant:
        results["control"] = json.loads(control.read_text(encoding="utf8"))
    (dest/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    (dest/"report.html").write_text(report(scores, args.variant, results.get("control")), encoding="utf8")
    print(dest/"report.html")


if __name__ == "__main__":
    main()
