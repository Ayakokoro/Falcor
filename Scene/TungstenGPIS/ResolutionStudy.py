"""Render and compare native image resolutions with the same GPIS assets.

Use --render for fresh captures, --resume after an interrupted run, or no arguments to rebuild the report.
Each capture runs in its own process to release the Falcor device and textures.
"""
import argparse
import base64
import csv
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from ValidateGPISLOD import LOD_DIR, compare, display
from ValidateOctree import SEED

OUT = LOD_DIR / "resolutions"
# Horizontal field of view in the fixed 36 mm cameras of the two .pyscene files.
FOV_X = {"DragonGPIS": 45., "ChessSet": 25.}
WIDTHS = (128, 256, 512, 1024)
EXTRAS = ("L4-gradient", "L4-point")
LABELS = ("L0", "L0-noise", *(f"L{i}-project" for i in range(1, 5)), *EXTRAS)


def complete(folder, scene, width):
    """Only resume whole camera runs, so an interrupted run cannot mix seed sequences."""
    try:
        doc = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return (
        (doc.get("scene"), doc.get("width"), doc.get("height")) == (scene, width, width // 2)
        and (doc.get("samples"), doc.get("frames")) == (128, 8)
        and doc.get("settings", {}).get("latticeMode") == 2
        and tuple(row.get("label") for row in doc.get("rows", [])) == LABELS
        and all((folder / (key + suffix)).is_file()
                for key in LABELS for suffix in (".png", "-normals.png", ".npz"))
    )


def render(resume=False):
    script = Path(__file__).with_name("ValidateGPISLOD.py")
    for width in reversed(WIDTHS):
        for scene in FOV_X:
            dest = OUT / scene / str(width)
            if resume and complete(dest, scene, width):
                print(f"Keeping {scene} at {width} x {width // 2}", flush=True)
                continue
            print(f"Rendering {scene} at {width} x {width // 2}", flush=True)
            subprocess.run([
                sys.executable, "-B", str(script), "--scene", scene, "--width", str(width),
                "--samples", "128", "--frames", "8", "--lattice-mode", "2",
                "--methods", "project", "--extra-cases", *EXTRAS, "--skip-grid",
                "--output", str(dest),
            ], check=True)


def pixel_scale(ref, fov_x):
    """Mean projected pixels per world unit at L0 hits, for a screen-parallel edge."""
    coverage = ref["coverage"]
    height, width = coverage.shape
    focal = width / (2 * math.tan(math.radians(fov_x) / 2))
    y, x = np.ogrid[:height, :width]
    u = (x + .5 - width / 2) / focal
    v = (y + .5 - height / 2) / focal
    # Stored depth is distance along a unit ray. Approximate the pixel's
    # subpixel rays by its central ray and convert to forward camera depth.
    z = ref["depth"] / np.sqrt(1 + u*u + v*v)
    valid = coverage > 0
    if not valid.any() or not (z[valid] > 0).all():
        raise ValueError("Expected a nonempty scene with positive hit distances")
    return float(np.average(focal / z[valid], weights=coverage[valid]))


def png(path, width, height):
    buf = path.read_bytes()
    if not buf.startswith(b"\x89PNG\r\n\x1a\n") or struct.unpack(">II", buf[16:24]) != (width, height):
        raise ValueError(f"Wrong image dimensions for {path}")
    return base64.b64encode(buf).decode("ascii")


def read_raw(path, width):
    with np.load(path) as src:
        raw = {k: src[k].astype(np.float64) for k in src.files}
    shape = (width // 2, width)
    if (raw["coverage"].shape != shape or raw["coverage_splits"].shape != (2, *shape)
            or raw["depth"].shape != shape or raw["hdr"].shape != (*shape, 3)
            or raw["normal"].shape != (*shape, 3) or not all(np.isfinite(v).all() for v in raw.values())):
        raise ValueError(f"Invalid arrays in {path}")
    splits = raw["coverage_splits"]
    if splits.min() < 0 or splits.max() > 1 or not np.array_equal(splits.mean(axis=0), raw["coverage"]):
        raise ValueError(f"Invalid paired hit masks in {path}")
    return raw


def block_average(field, size=4):
    h, w = field.shape[:2]
    return field.reshape(h//size, size, w//size, size, *field.shape[2:]).mean(axis=(1, 3))


def collect(scene, width, assets):
    folder = OUT / scene / str(width)
    doc = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if ((doc["scene"], doc["width"], doc["height"]) != (scene, width, width//2)
            or tuple(r["label"] for r in doc["rows"]) != LABELS):
        raise ValueError(f"Wrong or incomplete capture in {folder}")
    ref = read_raw(folder / "L0.npz", width)
    scale = pixel_scale(ref, FOV_X[scene])
    ref_blocks = display(block_average(ref["hdr"]))
    weights = block_average(ref["coverage"])
    ref_ms = doc["rows"][0]["lit_ms"]
    result = {}
    for row in doc["rows"]:
        label = row["label"]
        level = row["level"]
        asset = assets[level, row["method"] if level else "source"]
        seed = SEED + (1_000_000 if label == "L0-noise" else 0)
        if row["seed"] != seed or asset["file_bytes"] != row["bytes"]:
            raise ValueError(f"Inconsistent seed or GPIS file for {folder / label}")
        grid_widths = {o["voxel_width"] for o in asset["objects"]}
        if len(grid_widths) != 1:
            raise ValueError("A single projected width requires equal world spacing for all objects")
        h, = grid_widths
        raw = ref if label == "L0" else read_raw(folder / (label + ".npz"), width)
        # Recheck reported metrics against the saved float32 data before combining captures.
        for key, value in compare(raw, ref).items():
            if not math.isclose(value, row[key], rel_tol=2e-5, abs_tol=2e-6):
                raise ValueError(f"{folder / label} disagrees with stored {key}")
        block_delta = np.abs(display(block_average(raw["hdr"])) - ref_blocks).mean(axis=-1)
        row.update(
            scene=scene, width=width, height=width//2, samples=doc["samples"], frames=doc["frames"],
            grid=" + ".join("×".join(map(str, o["size"]["mean"])) for o in asset["objects"]),
            voxel_width=h, voxel_px=h*scale, texture_mib=asset["texture_bytes"]/2**20,
            coverage_pct=100*row["coverage"], coverage_rmse_pp=100*row["coverage_rmse"],
            split_rms_pp=100*math.sqrt(max(0., row["coverage_split_mse"])),
            block4_tm_foreground_mae=float(np.average(block_delta, weights=weights)),
            speedup=ref_ms/row["lit_ms"],
        )
        # Coverage values are exact multiples of 1/128. Preserve counts for the viewer.
        counts = np.rint(raw["coverage"]*doc["samples"]).astype(np.uint8)
        result[label] = dict(
            stats=row,
            lit=png(folder / (label+".png"), width, width//2),
            normals=png(folder / (label+"-normals.png"), width, width//2),
            coverage=base64.b64encode(counts.tobytes()).decode("ascii"),
        )
    return result, {k: doc[k] for k in ("settings", "samples", "frames", "warmup", "tm")}


def detail_sheet(scene, captures, kind):
    """A standalone comparison using the PNGs as-is with aligned SVG viewports."""
    name = "Dragon" if scene == "DragonGPIS" else scene
    title = "首碰法线" if kind == "normals" else "完整光照"
    # Regions in 128 x 64 reference coordinates. All boundaries are integer pixels at each size.
    x0, y0 = (14, 8) if scene == "DragonGPIS" else (24, 28)
    width, height = 1500, 154 + 218 * len(captures)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Microsoft YaHei, sans-serif" fill="#e8f2f5">',
        f'<title>{name} · {title} · 不同图像和体素分辨率的同一区域</title>',
        '<rect width="100%" height="100%" fill="#0c141a"/>',
        f'<text x="24" y="39" font-size="24" font-weight="bold">{name}　/　{title}局部对照</text>',
        '<text x="1476" y="38" text-anchor="end" fill="#9eb6c3" font-size="16">'
        '每行原生渲染　·　128 spp　·　L1 至 L4 均值投影　·　同一取景区域</text>',
        '<text x="24" y="82" fill="#9eb6c3" font-size="16">图像分辨率</text>',
    ]
    for level in range(5):
        label = f"L{level}-project" if level else "L0"
        x = 156 + level * 266
        grid = captures[max(captures)][label]["stats"]["grid"]
        desc = f"L{level}　{2**level} 倍格宽" if level else "L0　原始场"
        parts.extend([
            f'<text x="{x}" y="79" fill="#7ae5c5" font-size="17">{desc}</text>',
            f'<text x="{x}" y="101" fill="#b8cdd6" font-size="13">{grid}</text>',
        ])
        for i, (w, items) in enumerate(sorted(captures.items())):
            y = 117 + 218 * i
            factor = w // 128
            item = items[label]
            s = item["stats"]
            if level == 0:
                parts.extend([
                    f'<text x="24" y="{y+78}" font-size="18">{w} × {w//2}</text>',
                    f'<text x="24" y="{y+104}" fill="#a7bdc7" font-size="13">局部 {32*factor} × {22*factor}</text>',
                ])
            detail = f'{s["voxel_px"]:.2f} px / 体素'
            if kind == "lit":
                detail += f'　　光照 {s["lit_ms"]:.2f} ms'
            elif level:
                detail += f'　　法线角差 {s["normal_angle_deg"]:.2f}°'
            else:
                detail += '　　基准'
            parts.extend([
                f'<svg x="{x}" y="{y}" width="256" height="176" overflow="hidden" '
                f'viewBox="{x0*factor} {y0*factor} {32*factor} {22*factor}">',
                f'<image width="{w}" height="{w//2}" style="image-rendering:pixelated" '
                f'href="data:image/png;base64,{item[kind]}"/></svg>',
                f'<text x="{x}" y="{y+197}" font-size="14" fill="#c0d3dc">{detail}</text>',
            ])
    note = ("法线角差为全图共同可见区域的覆盖率加权均值。" if kind == "normals"
            else "光照为每帧 1 spp 的 GPIS 通道 GPU 耗时中位数，高光仍有采样噪声。")
    parts.append(f'<text x="24" y="{height-14}" fill="#a7bdc7" font-size="14">'
                 f'像素数为体素边长在原场首碰位置的平均投影估计。{note}低分辨率局部按相同尺寸放大。</text></svg>')
    (OUT / f"{scene}-{kind}.svg").write_text("\n".join(parts), encoding="utf-8")


def report():
    rows = []
    data = {}
    for scene in FOV_X:
        storage = json.loads((LOD_DIR / scene / "storage.json").read_text(encoding="utf-8"))
        assets = {(a["level"], a["method"]): a for a in storage["assets"]}
        data[scene] = {}
        baseline = None
        for width in WIDTHS:
            print(f"Checking {scene} {width}", flush=True)
            items, settings = collect(scene, width, assets)
            if settings["samples"] != 128 or settings["frames"] != 8 or settings["settings"]["latticeMode"] != 2:
                raise ValueError(f"Unexpected capture configuration in {scene} {width}")
            if baseline is not None and settings != baseline:
                raise ValueError(f"Capture settings changed for {scene} at {width}")
            baseline = settings
            data[scene][width] = items
            rows.extend(entry["stats"] for entry in items.values())
    for scene, captures in data.items():
        for kind in ("normals", "lit"):
            detail_sheet(scene, captures, kind)
    template = Path(__file__).with_name("ResolutionStudy.html").read_text(encoding="utf-8")
    script_data = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    (OUT / "index.html").write_text(template.replace("/*RESULTS*/", script_data), encoding="utf-8")
    first = ["scene", "width", "height", "label", "grid", "voxel_px", "coverage_rmse_pp", "split_rms_pp",
             "normal_angle_deg", "tm_foreground_mae", "block4_tm_foreground_mae", "lit_ms", "speedup"]
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=first + [k for k in rows[0] if k not in first])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} cases. Open {OUT / 'index.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--render", action="store_true", help="Re-render all native sizes before building the report.")
    action.add_argument("--resume", action="store_true", help="Render only missing or incomplete scene/size groups.")
    args = parser.parse_args()
    if args.render or args.resume:
        render(args.resume)
    report()

