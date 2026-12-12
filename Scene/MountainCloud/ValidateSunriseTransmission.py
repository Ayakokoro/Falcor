"""Compare full cloud chord survival before shading, using the same Sunrise camera."""
import argparse
import base64
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from ValidateSunrisePhase import ASSETS, ROIS

OUT = ASSETS / "transmission"
MODES = {
    "B": dict(coarse_pt=True),
    "C": {},
    "D": dict(density_first=True),
    "E": dict(density_first=True, refine_roots=True),
    "fine": dict(density_first=True, refine_roots=True),
    "short": dict(density_first=True, refine_roots=True),
}


def render(mode, cloud, samples, name):
    import falcor as f
    from RenderSunrise import SCENE, sunrise_graph
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=512, height=288, create_window=False, device=device)
    graph = sunrise_graph(cloud=cloud, budget=0., band=0., opacity_only=True,
                          graph=app.create_render_graph("Transmission"), **MODES[mode])
    graph.mark_output("Accumulate.output")
    app.render_graph = graph
    app.load_scene(SCENE / "Sunrise.pyscene")
    app.scene.camera.aspectRatio = 512 / 288
    # E uses ell=.052 and spacing=.020. In 'fine' halve the lattice
    # spacing. In 'short' halve ell at that same world-space spacing.
    if mode == "fine":
        graph.get_pass("GPIS").set_properties(dict(latticeSpacingInEll=.25))
    elif mode == "short":
        graph.get_pass("GPIS").set_properties(dict(cloudCorrelationLength=.026, latticeSpacingInEll=.01/.026))
    start = time.perf_counter()
    for i in range(1, samples+1):
        app.frame()
        if i in (1, samples//2, samples) or i % 256 == 0:
            rgba = graph.get_output("Accumulate.output").to_numpy().reshape(288, 512, 4)
            t = 1. - rgba[:, :, 0].astype(np.float64)
            if not np.isfinite(t).all() or t.min() < -1e-5 or t.max() > 1.00001 or np.any(t[:60] != 1):
                raise ValueError("Invalid cloud survival")
            print(name, i, round(time.perf_counter()-start, 2), t.mean(), flush=True)
            if i == samples//2:
                first = t
                first_depth = rgba[:, :, 3].astype(np.float64) + t
    # Alpha is -1 on misses. Adding the miss probability leaves E[depth * hit].
    depth = rgba[:, :, 3].astype(np.float64) + t
    if np.min(depth) < -1.e-5 or not np.all(np.isfinite(depth)) or depth.max() <= 1.:
        raise ValueError("Invalid depth output. Check the first-hit shader.")
    np.savez(OUT / (name + ".npz"), samples=samples, halves=np.stack((first, 2*t-first)),
             depth=np.stack((first_depth, 2*depth-first_depth)))


def report(prefix, samples):
    from RenderSunrise import write_png
    stats = {"partial": {}}
    rows = []
    for key in MODES:
        name = prefix + key
        with np.load(OUT / (name+".npz")) as data:
            if data["samples"] != samples:
                raise ValueError(f"Wrong sample count for {name}")
            t, depth = data["halves"], data["depth"]
            if not np.isfinite([t, depth]).all() or t.min() < -1.e-5 or t.max() > 1.00001:
                raise ValueError(f"Unexpected data in {name}")
        if key == "B":
            ref, ref_depth = t, depth
        # Select cloud boundaries with one independent half of the PT samples,
        # evaluate both estimators with the other half. Swap roles as a check.
        checks = []
        for train in (0, 1):
            mask = (ref[train] > .05) & (ref[train] < .95)
            a = t[1-train][mask]
            err = a - ref[1-train][mask]
            checks.append(dict(count=int(mask.sum()), mean_T=float(a.mean()),
                               bias_vs_B=float(err.mean()), rmse_vs_B=float(np.sqrt(np.mean(err**2)))))
        stats["partial"][key] = checks
        y = np.uint8(np.round(255*np.clip(t.mean(0), 0, 1)))
        write_png(OUT / (name+".png"), np.repeat(y[...,None], 3, axis=2))
        for region, (x0,y0,x1,y1) in ROIS.items():
            a = t[:, y0:y1, x0:x1]
            delta = a - ref[:, y0:y1, x0:x1]
            steps = np.diff(delta.mean(1), axis=1)
            z = depth[:, y0:y1, x0:x1]
            base_z = ref_depth[:, y0:y1, x0:x1]
            first_hit = z.mean((1, 2)) / (1 - a.mean((1, 2)))
            base_hit = base_z.mean((1, 2)) / (1 - ref[:, y0:y1, x0:x1].mean((1, 2)))
            stats.setdefault(region, {})[key] = dict(
                mean_T=float(a.mean()), bias_vs_B=float(delta.mean()),
                half_bias=delta.mean((1,2)).tolist(),
                mean_hit_distance=float(z.mean() / (1-a.mean())),
                half_hit_distance_bias=(first_hit-base_hit).tolist(),
                rmse_vs_B=float(np.sqrt(np.mean(delta.mean(0)**2))),
                cross_mse_vs_B=float(np.mean(delta[0]*delta[1])),
                column_cross_mse_vs_B=float(np.mean(steps[0]*steps[1])),
            )
            if region == "stripes":
                # This patch is opaque on almost every camera ray. Compare
                # conditional mean depth only if each half contains hits.
                base_t = ref[:, y0:y1, x0:x1]
                hits = (a < 1) & (base_t < 1)
                if not hits.all():
                    raise ValueError("Need more samples in the opaque cloud patch.")
                error = z / (1-a) - base_z / (1-base_t)
                jumps = np.diff(error.mean(1), axis=1)
                measure = stats[region][key]
                measure.update(depth_rmse=float(np.sqrt(np.mean(error.mean(0)**2))),
                               depth_cross_mse=float(np.mean(error[0]*error[1])),
                               depth_column_cross_mse=float(np.mean(jumps[0]*jumps[1])))
                # Shared, zero-centred scale in world units. Blue is nearer.
                offset = np.clip(error.mean(0)[...,None] / .25, -1, 1)
                rgb = 240. + np.maximum(offset,0)*np.array([-37,-150,-217]) + np.maximum(-offset,0)*np.array([-219,-139,-71])
                path = OUT / (name+"-depth-error.png")
                write_png(path, np.uint8(np.round(rgb)))
                img = base64.b64encode(path.read_bytes()).decode("ascii")
                label = {"fine": "E · 格距减半", "short": "细格距 · 相关长度减半"}.get(key, key)
                rows.append(f'<tr><td>{label}</td><td>{checks[0]["mean_T"]:.4f}</td>'
                            f'<td>{measure["mean_hit_distance"]:.4f}</td><td>{measure["depth_rmse"]:.4f}</td>'
                            f'<td><img width="200" height="144" alt="{key}" src="data:image/png;base64,{img}"></td></tr>')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<title>云海首碰对照</title><style>body{{font:16px/1.6 system-ui;background:#111820;color:#f2f4f7;margin:2% auto;max-width:1050px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:6px;border-bottom:1px solid #35404c}}
img{{display:block;image-rendering:pixelated}}</style>
<h2>纯云首碰 · {'未预过滤' if prefix else '预过滤'} · {samples} spp</h2>
<p>关闭山体、着色和多次散射。B 为粗网格体积 PT，C 为先转换再插值，D 为先插值密度再转换，E 在 D 上复核候选交点。</p>
<p>云边按 B 的前半样本透射率 5% 至 95% 选取，后半样本计算均值。其余数据来自主峰右下方竖纹区（50 × 36 像素）的全部样本。深度单位为世界距离，蓝色表示比 B 先碰到云，橙色表示更晚，色阶范围 ±0.25。</p>
<table><tr><th>模式</th><th>云边透射率</th><th>平均首碰距离</th><th>深度 RMSE</th><th>相对 B 的深度差</th></tr>
{''.join(rows)}</table></html>"""
    (OUT / (prefix+"compare.html")).write_text(html, encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--cloud", type=Path, default=ASSETS/"SunriseClouds.vdb")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.samples < 2 or args.samples % 2:
        parser.error("Use an even number of samples.")
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = "" if args.cloud.resolve() == (ASSETS/"SunriseClouds.vdb").resolve() else args.cloud.stem + "-"
    if args.mode:
        render(args.mode, args.cloud, args.samples, prefix+args.mode)
        return
    if not args.report_only:
        for key in MODES:
            with (OUT / (prefix+key+".log")).open("w") as log:
                subprocess.run([sys.executable, "-u", __file__, "--mode", key, "--samples", str(args.samples),
                                "--cloud", args.cloud], stdout=log, stderr=subprocess.STDOUT, check=True)
    info = dict(samples=args.samples, cloud=args.cloud.name, boxes_xyxy=ROIS, seed=20261024,
                note="Cloud only. Mean hit distance is conditional on hitting. Partial selects .05 < T_PT < .95 "
                     "with one half and compares the other, then swaps halves. T is the probability of no hit.",
                ell_and_spacing=dict(E=[.052,.02], fine=[.052,.01], short=[.026,.01]),
                stats=report(prefix, args.samples))
    (OUT/(prefix+"metrics.json")).write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print("Mode, partial T (held out), stripe first hit, bank T, bank noise-corrected RMSE")
    for key, row in info["stats"]["bank"].items():
        print(key, info["stats"]["partial"][key][0]["mean_T"], info["stats"]["stripes"][key]["mean_hit_distance"],
              row["mean_T"], math.sqrt(max(0, row["cross_mse_vs_B"])))


if __name__ == "__main__":
    main()
