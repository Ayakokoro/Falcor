"""Render the refined M1 forest and compare it to the fixed PBRT and Lambert frames.

Run with a Python that has NumPy and Pillow. The isolated runtime and all
results are written under --out. Use --report-only to re-export a capture.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes")).resolve()
REF = ROOT / "comparison/M1-wide-1024spp"
RELEASE = REPO / "build/windows-ninja-msvc/bin/Release"
SHADER = Path("shaders/RenderPasses/Voxelization/VisibleShading.slang")
CAPTURE = HERE / "capture_refined.py"
CAMERA = ROOT / "hybrid/forest.pyscene"
# Fixed before rendering, by maximizing the original block-ID coverage in
# a 160 x 120 rectangle. The exact, nonrectangular masks are reported separately.
DETAILS = {"detail_a": [386, 399, 546, 519], "detail_b": [677, 239, 837, 359]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ignore(directory, names):
    if Path(directory) == RELEASE:
        keep = {"Mogwai.exe", "D3D12", "plugins", "data", "python", "pythondist", "scripts", "shaders", "usd"}
        return [n for n in names if n not in keep and not n.lower().endswith(
            (".dll", ".manifest", ".json", ".pyd", ".ini", ".bin"))]
    return [n for n in names if n.endswith((".pdb", ".exp", ".lib")) or n == "__pycache__"]


def render(manifest, out, scene, change):
    if manifest.name != "scene-refined.json":
        raise ValueError("Use scene-refined.json from prepare_refined.py")
    for name, src in [("open_refined.py", "open_forest.py"), ("open_hybrid.py", "open_hybrid.py")]:
        if manifest.with_name(name).read_bytes() != (HERE / src).read_bytes():
            raise ValueError(f"Unexpected {name}. Rerun prepare_refined.py to refresh the launcher.")
    render_lambert(manifest, out, scene, change)


def render_lambert(manifest, out, scene, change):
    # Apply exactly the baseline Lambert change in an isolated copy. Do not
    # modify the Release shader, use a shared include directory, or rebuild.
    source = (RELEASE / SHADER).read_bytes()
    old = b"return frostBite.eval(l, v, h) + cookTorrence.eval(l, v, h);"
    new = b"return (l.z > 0.f && v.z > 0.f) ? frostBite.diffuse * (l.z / Pi) : float3(0.f);"
    assert source.count(old) == 1, "Unexpected Release BRDF"
    patched = source.replace(old, new)
    assert digest(patched) == change["lambert_sha256"], "BRDF differs from the original Lambert capture"
    record = dict(manifest=str(manifest), manifest_sha256=digest(manifest.read_bytes()), release_sha256=digest(source),
                  camera_sha256=digest(CAMERA.read_bytes()), lambert_sha256=digest(patched),
                  capture_sha256=digest(CAPTURE.read_bytes()))
    (out / "capture.json").write_text(json.dumps(record, indent=2))
    progress = out / "results.txt"
    progress.write_text("preparing isolated runtime")
    with tempfile.TemporaryDirectory(prefix="isolated-", dir=out) as temp:
        runtime = Path(temp) / "Release"
        shutil.copytree(RELEASE, runtime, ignore=ignore, copy_function=shutil.copyfile)
        (runtime / SHADER).write_bytes(patched)
        env = dict(os.environ, FALCOR_DEVMODE="0", MOANA_GRIDS=str(ROOT),
                   MOANA_REFINED_MANIFEST=str(manifest), MOANA_REFINED_OUT=str(out))
        print("Rendering M1 at 1280 x 540, 1024 spp", out, flush=True)
        with (out / "stdout.log").open("wb") as log:
            run = subprocess.run([runtime / "Mogwai.exe", "--headless", "--script", CAPTURE,
                                  "--logfile", out / "mogwai.log"], cwd=REPO, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        result = progress.read_text(encoding="utf-8")
        if run.returncode or result != "complete":
            raise RuntimeError(f"Mogwai returned {run.returncode}. See {out / 'stdout.log'}\n{result}")
        log = (out / "mogwai.log").read_text(errors="replace").lower().replace("\\", "/")
        assert runtime.as_posix().lower() in log, "Isolated shader path not found in Mogwai log"
        expected = f"Loaded {len(scene['prototypes'])} voxel prototypes and {len(scene['instances'])} instances"
        assert expected.encode() in (out / "stdout.log").read_bytes(), expected
        assert digest(manifest.read_bytes()) == record["manifest_sha256"], "Scene changed during capture"
    assert (RELEASE / SHADER).read_bytes() == source


def interactive(out, stats, regions, previous):
    html = (HERE / "comparison.html").read_text(encoding="utf-8")
    tabs = [("compare.html", "PBRT 与细化结果"), ("before-after.html", "细化前后")]
    if previous:
        html = html.replace("PBRT 三角网格", "原始 Lambert 网格").replace("PBRT v4 · 三角网格", "原始 Lambert 网格")
        html = html.replace("Falcor 相对 PBRT", "细化后相对细化前")
    links = "".join(f'<a href="{path}" style="color:#c0eee6;margin-right:20px">{title}</a>'
                    for path, title in [*tabs, ("blocks.png", "查看 A、B 两块的位置")])
    html = html.replace("<nav>", f'<div style="margin-top:10px">{links}</div><nav>')
    labels = dict(frame="全画面", detail_a="A 块附近", detail_b="B 块附近", fine_forest="左侧林区",
                  coarse_forest="中部林区", shore="岸边", shallows="右下浅水区")
    boxes = [dict(label=label, box=regions.get(key), change=f"{100*(stats[key]['ratio_Y']-1):+.2f}%")
             for key, label in labels.items()]
    fields = dict(view="M1 森林海岸 · 局部细化", width=1280, height=540, exposure=2.75,
                  model="细化后的 Lambert 网格", regions=json.dumps(boxes),
                  description="两侧均使用 Lambert 陆地材质和折射率 1.1 的三角形海面。"
                              "Falcor 在 isMountainB 的 A、B 两块以细网格替代粗网格。"
                              "两个新增选框分别覆盖原画面中 A、B 最集中的区域，框内含其他物体。其余选区沿用原始 M1 对照的屏幕坐标。")
    for key, value in fields.items():
        html = html.replace("@@" + key + "@@", str(value))
    images = dict(pbrt="baseline" if previous else "pbrt", voxel="refined",
                  difference="refinement-difference" if previous else "difference")
    for key, name in images.items():
        data = base64.b64encode((out / (name + ".png")).read_bytes()).decode("ascii")
        html = html.replace("@@" + key + "@@", "data:image/png;base64," + data)
    assert "@@" not in html
    (out / tabs[int(previous)][0]).write_text(html, encoding="utf-8")


def board(out, before, after):
    image = Image.new("RGB", (1280, 3 * 604), "#101518")
    d = ImageDraw.Draw(image)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 27)
    info = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 22)
    for i, (name, label, color) in enumerate([
        ("pbrt", "PBRT v4   /   Triangle meshes", "#f6ca88"),
        ("baseline", "Falcor   /   Original Lambert", "#adc5ec"),
        ("refined", "Falcor   /   Refined Lambert", "#6ce2db"),
    ]):
        y = i * 604
        d.rectangle((20, y+18, 25, y+46), fill=color)
        d.text((40, y+32), label, anchor="lm", font=title, fill="#f0f4f7")
        right = "M1 wide    /    1280 × 540    /    1024 spp    /    +2.75 EV"
        if i:
            right = f"Mean luminance vs PBRT     {100*([before,after][i-1]['frame']['ratio_Y']-1):+.2f}%"
        d.text((1258, y+32), right, anchor="rm", font=info, fill="#c0cdd0")
        with Image.open(out / (name + ".png")) as src:
            image.paste(src, (0, y+64))
    image.save(out / "comparison.png")


def block_map(out, ids, footprint, first_fine):
    """Display the first camera hit, before stochastic coverage, at native resolution."""
    image = Image.new("RGB", (1280, 648), "#101518")
    pixels = np.empty((*ids.shape, 3), dtype=np.uint8)
    pixels[:] = (85, 96, 111)
    title = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 19)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
    draw = ImageDraw.Draw(image)
    groups = [(first_fine, "细化 A 块", (65, 225, 190)), (first_fine+1, "细化 B 块", (112, 169, 255)),
              (2, "isMountainB 其余部分", (249, 180, 101)), (-1, "其他体素", (85, 96, 111)),
              (0, "海面或背景", (28, 38, 53))]
    for k, (i, label, color) in enumerate(groups):
        if i >= 0:
            pixels[ids == i] = color
        x = 22 + 254*k
        draw.rectangle((x, 565, x+19, 584), fill=color)
        draw.text((x+28, 574), label, font=title, anchor="lm", fill="#edf3fa")
        note = "首次候选命中" if i == -1 else "无体素命中"
        if i > 0:
            median = footprint[i].get("pixels_per_voxel_p10_p50_p90")
            note = f"体素边长中位数 {median[1]:.3f} 像素" if median else "未命中"
        draw.text((x, 613), note, font=small, anchor="lm", fill="#bbccd8")
    image.paste(Image.fromarray(pixels))
    image.save(out / "blocks.png")


def report(manifest, out, scene, first_fine, c):
    record = read(out / "capture.json")
    assert record["manifest_sha256"] == digest(manifest.read_bytes())
    assert record["camera_sha256"] == digest(CAMERA.read_bytes())
    assert (out / "results.txt").read_text() == "complete"
    capture = read(out / "metrics.json")
    assert capture["spp"] == 1024 and capture["focal_mm"] == 2100
    ref = c.pfm(REF / "pbrt-reference.pfm")
    image = np.load(out / "coast.npy")
    assert ref.shape == image.shape == (540, 1280, 3) and np.isfinite(image).all()
    assert np.isclose(image.mean(), capture["mean"])
    tool = c.native.with_name("imgtool.exe")

    def convert(src, dst):
        subprocess.run([tool, "convert", "--outfile", dst, src], check=True)

    with tempfile.TemporaryDirectory(prefix="linear-", dir=out) as temp:
        pfm = Path(temp) / "linear.pfm"
        convert(REF / "lambert/lambert.exr", pfm)
        old = c.pfm(pfm)
        with pfm.open("wb") as f:
            f.write(b"PF\n1280 540\n-1.0\n")
            np.ascontiguousarray(image[::-1], dtype="<f4").tofile(f)
        convert(pfm, out / "refined.exr")
        convert(out / "refined.exr", pfm)
        assert np.array_equal(c.pfm(pfm), image)

    # Fixed screen regions and the same mask for each pair avoid comparing
    # different populations when the refined geometry changes the first hit.
    diag = np.load(out / "coast-diag.npy")
    assert diag.shape == (540, 1280, 4) and np.isfinite(diag).all()
    ids = diag[..., 2].astype(np.uint8)
    valid = diag[..., 3] > 0
    assert np.array_equal(ids > 0, valid) and np.array_equal(ids, diag[..., 2])
    assert ids.max() <= len(scene["prototypes"]) and np.all(diag[valid, 1] > 0)
    with Image.open(REF / "first-hit-id.png") as src:
        original_b = np.asarray(src) == 2
    refined = ids >= first_fine
    assert refined.any(), "No first hits on the new fine grids"
    Image.fromarray(ids).save(out / "first-hit-id.png")
    groups = dict(original_b=original_b, refined_hits=refined, remaining_b=ids == 2)
    # Use the original shot's pixel positions so the comparison also includes
    # silhouettes that disappeared or changed first-hit ID after refinement.
    probe = REPO / "build/moana-b-partition/cells.npy"
    if probe.is_file():
        first = np.load(probe)
        assert np.array_equal(first[..., 3] == 2, original_b)
        block_id = first[..., :3].astype(np.int32) // 64
        for label, index in (("a", (4, 5, 14)), ("b", (5, 5, 14))):
            groups["old_block_" + label] = original_b & np.all(block_id == index, axis=2)
        groups["old_blocks_ab"] = groups["old_block_a"] | groups["old_block_b"]
        assert groups["old_blocks_ab"].sum() == 122046
        Image.fromarray(groups["old_blocks_ab"]).save(out / "original-ab-mask.png")
    before, after, change = c.analyze(ref, old), c.analyze(ref, image), c.analyze(old, image)
    for key, (x0, y0, x1, y1) in DETAILS.items():
        box = np.s_[y0:y1, x0:x1]
        before[key] = c.measure(ref[box], old[box])
        after[key] = c.measure(ref[box], image[box])
        change[key] = c.measure(old[box], image[box])
    for key, mask in groups.items():
        if mask.any():
            before[key] = c.measure(ref[mask], old[mask])
            after[key] = c.measure(ref[mask], image[mask])
            change[key] = c.measure(old[mask], image[mask])
    footprint = {}
    for i, entry in enumerate(scene["prototypes"], 1):
        mask = ids == i
        group = dict(file=entry["file"], pixels=int(mask.sum()))
        if mask.any():
            px = 1 / diag[mask, 1]
            group.update(pixels_per_voxel_p10_p50_p90=np.percentile(px, [10, 50, 90]).tolist(),
                         within_5_percent_of_one=float(np.mean(abs(px-1) <= .05)))
        footprint[i] = group
    data = dict(**capture, exposure_EV=c.EXPOSURE, inputs=record,
                reference=str(REF / "pbrt-reference.exr"), baseline=str(REF / "lambert/lambert.exr"),
                model="Direct environment lighting. Lambert voxels and triangle ocean at eta 1.1.",
                first_hit="Single diagnostic ray before stochastic coverage. IDs start at 1, zero includes water or background.",
                first_fine_id=first_fine, footprint_by_id=footprint,
                original_b_pixels_now_fine=int((original_b & refined).sum()),
                regions_xyxy_exclusive={**c.REGIONS, **DETAILS}, baseline_vs_pbrt=before,
                refined_vs_pbrt=after, refined_vs_baseline=change)
    (out / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    for name, frame in [("pbrt", ref), ("baseline", old), ("refined", image),
                        ("difference", 4*abs(ref-image)), ("refinement-difference", 4*abs(old-image))]:
        c.display(frame).save(out / (name + ".png"))
    board(out, before, after)
    block_map(out, ids, footprint, first_fine)
    interactive(out, after, data["regions_xyxy_exclusive"], False)
    interactive(out, change, data["regions_xyxy_exclusive"], True)
    for key in after:
        print(key, "linear RGB MAE", before[key]["linear_RGB_MAE"], "->", after[key]["linear_RGB_MAE"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    manifest, out = args.manifest.resolve(strict=True), args.out.resolve()
    if out in (REF, REF / "lambert"):
        parser.error("Choose a separate directory to preserve the reference and the baseline")
    # The existing comparison module selects its M1 settings on import.
    sys.argv.append("--coast")
    import compare as c
    assert c.EXPOSURE == 2.75 and c.resolution == (1280, 540)
    scene = read(manifest)
    first_fine = len(read(ROOT / "hybrid/scene-hybrid.json")["prototypes"]) + 1
    assert first_fine == 20 and len(scene["prototypes"]) >= first_fine
    assert scene["ocean"]["eta"] == 1.1 and (CAMERA.read_bytes() == (HERE / "forest.pyscene").read_bytes())
    status = read(REF / "pbrt-status.json")
    baseline = read(REF / "lambert/comparison.json")
    assert status["phase"] == "complete" and status["spp"] == baseline["spp"] == 1024
    assert baseline["view"] == "M1 - Forest coast 1 to 1" and baseline["first_hit_identical"]
    assert baseline["regions_xyxy_exclusive"] == c.REGIONS
    out.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        render(manifest, out, scene, baseline["change"])
    report(manifest, out, scene, first_fine, c)


if __name__ == "__main__":
    main()
