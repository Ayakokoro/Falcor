"""Compare M1 with the original LODs, finer DunesB and extra MountainB cells."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from compare import M1_EXPOSURE, display, measure
from m1_subset import HERE, OUT
from reference import base, native, pfm

ROOT = OUT / "detail"
VIEWS = {"before": "原始自动 LOD", "leaf": "仅沿岸使用 LOD 0", "detail": "沿岸 LOD 0 + 右上角细化"}
REGIONS = {"右上角": [1010, 0, 1160, 125], "沿岸树冠": [856, 185, 1120, 278],
           "中段岸边": [720, 200, 940, 394]}


def capture(view, lambert=False):
    folder = (ROOT / "lambert" if lambert else ROOT) / view
    folder.mkdir(parents=True, exist_ok=True)
    manifest = (OUT / "scene-subset.json") if view == "before" else ROOT / f"scene-{view}.json"
    if lambert:
        from render_refined import REF, read, render_lambert
        render_lambert(manifest, folder, read(manifest), read(REF / "lambert/comparison.json")["change"])
        assert np.array_equal(np.load(folder / "coast-diag.npy"), np.load(ROOT / view / "coast-diag.npy"))
        return
    env = dict(os.environ, MOANA_REFINED_OUT=str(folder), MOANA_REFINED_MANIFEST=str(manifest))
    exe = base / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
    with (folder / "stdout.log").open("wb") as log:
        subprocess.run([exe, "--headless", "--script", HERE / "capture_refined.py",
                        "--logfile", folder / "mogwai.log"], env=env, cwd=base, check=True,
                       stdout=log, stderr=subprocess.STDOUT)


def measurements(reference, frame):
    values = {"全画面": measure(reference, frame)}
    for key, (x1,y1,x2,y2) in REGIONS.items():
        crop = np.s_[y1:y2,x1:x2]
        values[key] = measure(reference[crop], frame[crop])
    return values


def links(with_pbrt):
    pages = [("compare.html", "三组 Lambert 细节"), ("brdf.html", "与默认着色对照")]
    if with_pbrt:
        pages.append(("pbrt.html", "与 PBRT 对照"))
    anchors = "".join(f'<a style="color:#a4ede2" href="{p}">{s}</a>' for p,s in pages)
    return f'<nav style="justify-content:flex-start;gap:22px;margin:12px 0">{anchors}</nav>'


def pair_page(folder, reference, frame, nav, default=False):
    """Use the same geometry and exposure for the two detailed-frame comparisons."""
    import io

    def url(linear):
        buf = io.BytesIO()
        display(linear, exposure=M1_EXPOSURE).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    html = (HERE / "comparison.html").read_text(encoding="utf-8")
    html = html.replace("Moana 整岛", "Moana M1 子场景").replace("</header>", "</header>" + nav)
    if default:
        html = html.replace("PBRT 三角网格", "Frostbite + GGX").replace("PBRT v4 · 三角网格", "Frostbite + GGX")
        html = html.replace("Falcor 相对 PBRT", "Lambert 相对 Frostbite + GGX")
    stats = measurements(reference, frame)
    regions = [dict(label=key, box=REGIONS.get(key), change=f"{100*(s['ratio_Y']-1):+.2f}%")
               for key, s in stats.items()]
    description = ("两侧使用相同的九份体素网格，首次命中和 LOD 记录完全一致。仅切换陆地反射模型。"
                   if default else "两侧的陆地均使用 Lambert。左侧为项目版 PBRT 三角网格，右侧为沿岸和右上角细化后的体素。")
    fields = dict(width=1280, height=540, exposure=M1_EXPOSURE, regions=json.dumps(regions),
                  view="反射模型对照" if default else "Lambert 与 PBRT",
                  model="Falcor Lambert", description=description + "海面沿用折射率 1.1 的三角网格。",
                  pbrt=url(reference), voxel=url(frame), difference=url(4*abs(frame-reference)))
    for key, value in fields.items():
        html = html.replace("@@" + key + "@@", str(value))
    assert "@@" not in html
    (folder / ("brdf.html" if default else "pbrt.html")).write_text(html, encoding="utf-8")


def report(lambert=False, *, write_hdr=True):
    out = ROOT / "lambert" if lambert else ROOT
    reference_spp = 1024 if lambert else 32
    ref_path = OUT / f"pbrt-{reference_spp}spp.pfm"
    reference = pfm(ref_path) if ref_path.is_file() and ref_path.with_suffix(".exr").is_file() else None
    if reference is None:
        reference_spp = None
        print("No matching PBRT reference yet. Exporting the Falcor views independently.")
    else:
        assert reference.shape == (540,1280,3)
    nav = links(reference is not None)
    result = dict(reference_spp=reference_spp, falcor_spp=1024, exposure_EV=M1_EXPOSURE, regions=REGIONS, metrics={},
                  land_brdf="Lambert" if lambert else "Frostbite + GGX")
    images = []
    for view, label in VIEWS.items():
        folder = out / view
        assert (folder / "results.txt").read_text() == "complete"
        meta = json.loads((folder / "metrics.json").read_text())
        assert meta["spp"] == 1024 and meta["view"] == "M1 - Forest coast 1 to 1"
        frame = np.load(folder / "coast.npy")
        diag = np.load(folder / "coast-diag.npy")
        assert frame.shape == (540,1280,3) and np.isfinite(frame).all()
        if view == "before":
            assert np.array_equal(diag, np.load(OUT / "subset-diag.npy"))
        if view == "detail":
            assert (diag[...,2] >= 7).any()
        shore = diag[...,2] == 4
        lod1 = int((diag[shore,0] > diag[shore,1]).sum())
        assert shore.any() and (lod1 > 0) == (view == "before")
        stats = dict(shore_hits=int(shore.sum()), shore_coarse_hits=lod1,
                     shore_median_px=float(np.median(1/diag[shore,1])))
        if reference is not None:
            stats.update(measurements(reference, frame))
        if lambert:
            from render_refined import CAMERA, REF, digest, read
            record = read(folder / "capture.json")
            assert record["lambert_sha256"] == read(REF / "lambert/comparison.json")["change"]["lambert_sha256"]
            assert record["camera_sha256"] == digest(CAMERA.read_bytes())
            assert record["manifest_sha256"] == digest(Path(record["manifest"]).read_bytes())
            assert np.array_equal(diag, np.load(ROOT / view / "coast-diag.npy"))
            assert read(ROOT / view / "metrics.json")["spp"] == meta["spp"]
            original = np.load(ROOT / view / "coast.npy")
            stats["first_hit_identical"] = True
            stats["lambert_vs_default"] = {
                key: {"ratio_Y": item["ratio_Y"], "linear_RGB_MAE": item["linear_RGB_MAE"]}
                for key, item in measurements(original, frame).items()
            }
            if reference is not None:
                stats["default_vs_pbrt"] = measurements(reference, original)
            if view == "detail":
                if reference is not None:
                    pair_page(out, reference, frame, nav)
                pair_page(out, original, frame, nav, default=True)
        result["metrics"][view] = stats
        if write_hdr:
            with (folder / "frame.pfm").open("wb") as f:
                f.write(b"PF\n1280 540\n-1.0\n")
                np.ascontiguousarray(frame[::-1],dtype="<f4").tofile(f)
            subprocess.run([native.with_name("imgtool.exe"), "convert", "--outfile",
                            folder / "frame.exr", folder / "frame.pfm"], check=True)
        display(frame, exposure=M1_EXPOSURE).save(folder / "frame.png")
        url = base64.b64encode((folder / "frame.png").read_bytes()).decode()
        images.append(f'<img alt="{label}" src="data:image/png;base64,{url}">')
    (out / "metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    html = (HERE / "detail.html").read_text(encoding="utf-8")
    html = html.replace("@@exposure@@", str(M1_EXPOSURE))
    if lambert:
        html = html.replace("默认反射模型", "陆地 Lambert").replace("</small>", "</small>" + nav)
        html = html.replace("树冠细节对照", "Lambert 树冠细节对照")
    html = html.replace("@@images@@", "".join(images)).replace("@@regions@@", json.dumps(REGIONS))
    (out / "compare.html").write_text(html,encoding="utf-8")
    if reference is not None:
        for key in REGIONS:
            print(key, [result["metrics"][v][key]["linear_RGB_MAE"] for v in VIEWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true")
    mode.add_argument("--previews-only", action="store_true", help="Refresh displays and metrics without rendering or rewriting HDR files")
    parser.add_argument("--lambert", action="store_true", help="Render in isolation and compare with the 1024 spp PBRT subset")
    args = parser.parse_args()
    if not (args.report_only or args.previews_only):
        for view in VIEWS:
            capture(view, args.lambert)
    report(args.lambert, write_hdr=not args.previews_only)
