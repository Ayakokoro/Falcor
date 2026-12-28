"""Compare Dragon's native global mirrors with existing 1D Lattice measurements.

    python -B Scene/CorrelatedLayers/ValidateGlobalMirror.py
    python -B Scene/CorrelatedLayers/ValidateGlobalMirror.py --reference build/FCC/MirrorGradient/wide --out build/FCC/MirrorGradient/global-wide

Read the camera resolution, seed ranges, emitter and profiling schedule from
an existing ValidateMirrorGradient.py report. Only the two global passes run.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Fields import ROOT, falcor
from Render import display, png
from ValidateFCC import timings
from ValidateLatticeLighting import Y


BASE = ROOT / "build/FCC/MirrorGradient"
NAMES = {"fcc": "FCC Cached · 全局镜面", "recache": "ReCache · 全局镜面",
         "bsdf": "一维 Lattice · 原始采样", "mis": "一维 Lattice · MIS"}


def read_reference(folder):
    ref = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    a = SimpleNamespace(**ref["args"])
    seeds = sorted(a.seed)
    if (ref["scene"] != "DragonGPIS" or a.width < 1 or a.height < 1 or a.spp < 2 or
            not seeds or seeds[0] < 0 or seeds[-1] + a.spp > 2**32 or
            any(y - x < a.spp for x, y in zip(seeds, seeds[1:])) or a.spp * len(seeds) != ref["total_spp"]):
        raise ValueError("Expected a Dragon mirror report with disjoint frame seeds")
    for mode in ("bsdf", "mis"):
        row = ref["results"][mode]
        expected = dict(shaderballReference=True, shaderballSize=a.size, shaderballEnvScale=a.env_scale,
                        useMirrorNEE=True, useNEE=mode == "mis", useMIS=mode == "mis")
        if any(row["settings"].get(k) != v for k, v in expected.items()):
            raise ValueError(f"Mismatched {mode} mirror settings in {folder}")
        frames = row["frame_means_y"]
        if len(frames) != ref["total_spp"] or not np.isclose(np.mean(frames), row["mean_y"]):
            raise ValueError(f"Invalid {mode} frame statistics")
        with np.load(folder / f"{mode}.npz") as raw:
            rgb, var = raw["rgb"], raw["variance_y"]
            if (rgb.shape != (a.height, a.width, 3) or var.shape != rgb.shape[:2] or
                    not np.isclose((rgb @ Y).mean(), row["mean_y"]) or
                    not np.isclose(var.mean(), row["mean_pixel_variance_y"]) or
                    not row["gpu_ms_per_spp"]["median_ms"] > 0):
                raise ValueError(f"Invalid {mode} arrays or timing in {folder}")
    return ref, a


def capture(app, graph, gp, a, renderer, settings, path):
    props = gp.properties
    for key, value in settings.items():
        actual = props.get(key)
        if actual is None or not (np.isclose(actual, value) if isinstance(value, float) else actual == value):
            raise RuntimeError(f"Expected {key}={value}, got {actual}")
    profile = SimpleNamespace(warmup=a.warmup, frames=a.frames, freeze=False)
    gpu = timings(app, profile, "cached" if renderer == "fcc" else "recache")["GPIS"]
    mean = np.zeros((a.height, a.width, 3))
    m2 = np.zeros(mean.shape[:2])
    frames = []
    for seed in a.seed:
        # Reset both the realization and the pixel jitter after profiling.
        gp.set_properties(dict(seed=seed ^ 1))
        gp.set_properties(dict(seed=seed))
        for i in range(a.spp):
            app.frame()
            rgba = graph.get_output("GPIS.color").to_numpy().reshape(a.height, a.width, 4)
            if not np.isfinite(rgba).all():
                raise RuntimeError(f"Nonfinite pixel in {path.name} at frame {seed+i}")
            rgb = rgba[..., :3]
            frames.append(rgb.mean(axis=(0, 1), dtype=float) @ Y)
            delta = rgb - mean
            mean += delta / len(frames)
            m2 += (delta @ Y) ** 2 * ((len(frames) - 1) / len(frames))
    frames = np.asarray(frames)
    variance = m2 / (len(frames) - 1)
    if frames.mean() <= 0 or variance.mean() <= 0:
        raise RuntimeError(f"No measurable lighting variation in {path.name}")
    png(display(mean), path.with_suffix(".png"))
    np.savez_compressed(path.with_suffix(".npz"), rgb=mean, variance_y=variance)
    return dict(settings=settings, gpu_ms_per_spp=gpu, frame_means_y=frames.tolist(),
                mean_y=float(frames.mean()), se_y=float(frames.std(ddof=1) / np.sqrt(len(frames))),
                mean_pixel_variance_y=float(variance.mean()))


def compare(rows):
    reference = rows["bsdf"]
    for row in rows.values():
        delta = np.asarray(row["frame_means_y"]) - reference["frame_means_y"]
        row.update(paired_with="bsdf", delta_y=float(delta.mean()),
                   delta_se=float(delta.std(ddof=1) / np.sqrt(len(delta))))
    pair = np.asarray(rows["fcc"]["frame_means_y"]) - rows["recache"]["frame_means_y"]
    return dict(delta_y=float(pair.mean()), delta_se=float(pair.std(ddof=1) / np.sqrt(len(pair))))


def write_html(out, report):
    a = report["args"]
    gallery, table = [], []
    pair = report["fcc_minus_recache"]
    for path, name in NAMES.items():
        row = report["results"][path]
        gallery.append(f'<a href="{path}.png"><img src="{path}.png" alt="{name}">{name}</a>')
        diff = f'{row["delta_y"]:+.4g} ± {row["delta_se"]:.3g}' if path != "bsdf" else '基准'
        table.append(f'<tr><td><a href="{path}.npz">{name}</a></td>'
                     f'<td>{row["mean_y"]:.6f}</td><td>{diff}</td><td>{row["mean_pixel_variance_y"]:.5g}</td>'
                     f'<td>{row["gpu_ms_per_spp"]["median_ms"]:.3f}</td></tr>')
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dragon · FCC 与 ReCache 镜面反射</title>
<style>
body{{font:15px/1.6 system-ui,sans-serif;background:#12181b;color:#edf2f2;max-width:1080px;margin:24px auto;padding:0 16px}}
h1{{font-size:26px}}h2{{font-size:18px;margin:18px 0 6px}}p{{color:#c2cfd3;margin:7px 0}}a{{color:#92e4ce;text-decoration:none}}
section{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px;text-align:center;align-items:center}}img{{display:block;width:100%;margin-bottom:4px}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:8px;border-bottom:1px solid #344044}}th:first-child,td:first-child{{text-align:left}}
@media(max-width:720px){{section{{grid-template-columns:1fr}}}}
</style><h1>Dragon · FCC 与 ReCache 镜面反射</h1>
<p>{a["width"]} × {a["height"]} · {report["total_spp"]} spp · 方灯边长 {a["size"]:g} · 环境倍率 {a["env_scale"]:g} · 无地面和方向光 · {report["gpu"]}</p>
<p>FCC 与 ReCache 每帧各生成一个全局随机场，直接用场的梯度计算镜面反射。下排为已渲染的一维 Lattice 参照。各图采用相同的色调映射。</p>
<section>{''.join(gallery)}</section>
<h2>未降噪的线性亮度统计</h2>
<div><table><thead><tr><th>路径</th><th>平均亮度</th><th>亮度差 ± 配对标准误</th>
<th>像素方差均值</th><th>GPU 毫秒/帧</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<p>表中亮度差以一维 Lattice 原始采样为基准。FCC 减 ReCache 的平均亮度差为 {pair["delta_y"]:+.4g} ± {pair["delta_se"]:.3g}。配对统计按相同帧种子计算全图平均亮度差，再估计标准误。各方法的随机场不同，亮度差包含模型差异。</p>
<p>GPU 时间取预热后 {a["frames"]} 帧完整 GPIS 通道的中位数，包含全局场生成，不含回读。一维 Lattice 数据和时间沿用已有报告。点击图片查看原图，点击表内路径获取线性 RGB 与方差。<a href="report.json">逐帧数据</a></p></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")


def run(reference, out):
    if reference.is_file():
        reference = reference.parent
    ref, a = read_reference(reference)
    if reference.resolve() == out.resolve():
        raise ValueError("Use a different output folder to preserve the Lattice report")
    out.mkdir(parents=True, exist_ok=True)
    results = {mode: ref["results"][mode] for mode in ("bsdf", "mis")}
    for mode in results:
        with np.load(reference / f"{mode}.npz") as raw:
            png(display(raw["rgb"]), out / f"{mode}.png")
            np.savez_compressed(out / f"{mode}.npz", rgb=raw["rgb"], variance_y=raw["variance_y"])
    folder = ROOT / "Scene/DragonGPIS"
    f = falcor()
    app = f.Testbed(width=a.width, height=a.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(folder / "DragonGPIS.pyscene")
    app.scene.camera.aspectRatio = a.width / a.height
    report = dict(scene=ref["scene"], args=dict(vars(a), out=str(out)), gpu=app.device.info.adapter_name, reference=str(reference),
                  reference_gpu=ref["gpu"], total_spp=ref["total_spp"], results=results)
    common = dict(sdfBSDF="conductor", shaderballReference=True, shaderballSize=a.size, shaderballEnvScale=a.env_scale,
                  sdfGroundEnabled=False, sdfSunEnabled=False, sdfSkyLighting=False, sdfUseSceneEnvMap=False,
                  maxScatters=20, freezeRealization=False, kappa=2., band=3., seed=a.seed[0], useNEE=False, useMIS=False)
    for renderer in ("recache", "fcc"):
        options = dict(common, fccMode="off")
        if renderer == "fcc":
            options.update(fccMode="cached", fccSparse=True, fccTileSize=8)
        graph = app.create_render_graph("Mirror_" + renderer)
        gp = graph.create_pass("GPIS", "ReCacheGPISPass", dict(options, sdfFile=str(folder / "DragonGPIS.gpis")))
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        row = results[renderer] = capture(app, graph, gp, a, renderer, options, out / renderer)
        print(f'{renderer}: Y={row["mean_y"]:.6f}, var={row["mean_pixel_variance_y"]:.5g}, '
              f'{row["gpu_ms_per_spp"]["median_ms"]:.3f} ms', flush=True)
        del gp, graph
    report["fcc_minus_recache"] = compare(results)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_html(out, report)
    print(out / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=BASE / "preview", help="Existing 1D report directory or report.json")
    parser.add_argument("--out", type=Path, default=BASE / "global64")
    args = parser.parse_args()
    run(args.reference, args.out)
