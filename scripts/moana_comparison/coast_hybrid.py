"""Prepare, render and compare M1 with a triangle beach and voxel vegetation.

Run with the same Python as compare_detail.py. In Mogwai, use the generated
open_coast.py. Previews (--spp 8, for example) have their own output folder.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes")).resolve()
M1 = ROOT / "subset/M1"
DETAIL = M1 / "detail"
BASELINE = DETAIL / "lambert/detail"
OUT = BASELINE.parent / "hybrid"
MANIFEST = "scene-coast.json"
REGIONS = {"沙滩": (860, 340, 940, 380), "水线": (1000, 248, 1180, 322),
           "浅水区": (1020, 380, 1280, 540), "林区": (57, 91, 403, 317)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_refined_coast(scene, vegetation, grid):
    import struct
    import numpy as np
    from cut_coarse import cut
    from prepare_refined import spatial_levels
    from refine_coast_vegetation import LOW, HIGH, SCALE

    folder = ROOT / "refined/M1-coast"
    fine = folder / "fine/isCoastlineVegetation-M1.bin"
    coarse = folder / "coarse/isCoastlineVegetation.bin"
    for suffix in ("", ".vmat", ".meta"):
        Path(str(fine) + suffix).resolve(strict=True)
    if not coarse.with_suffix(".bin.meta").is_file():
        cut(vegetation, coarse, LOW, HIGH)

    def cells(path, level):
        header, counts, tree = spatial_levels(path)
        origin = np.array(struct.unpack_from("<3f", header))
        pitch = struct.unpack_from("<f", header, 12)[0]
        xyz = np.zeros((1, 3), dtype=int)
        start = 0
        for count in counts[:level]:
            masks = tree[start:start+count, 1]
            parent, octant = np.nonzero(masks[:, None] & (1 << np.arange(8)))
            xyz = xyz[parent] * 2 + ((octant[:, None] >> np.arange(3)) & 1)
            start += count
        return origin, pitch, xyz

    # At level 7 the refined grid has the same pitch as the old leaves.
    # Check actual occupied cells, including the cut, before combining them.
    origin, pitch, original = cells(vegetation, 10)
    remaining_origin, remaining_pitch, remaining = cells(coarse, 10)
    fine_origin, fine_pitch, detail = cells(fine, 10 - (SCALE.bit_length() - 1))
    inside = np.all((original >= LOW) & (original < HIGH), axis=1)
    if (not np.array_equal(origin, remaining_origin) or remaining_pitch != pitch or
            not np.array_equal(original[~inside], remaining) or fine_pitch * SCALE != pitch or
            np.max(abs(origin + pitch * np.array(LOW) - fine_origin)) > 0.01):
        raise ValueError("Inconsistent coast layout or overlap between fine and coarse grids")
    if set(map(tuple, original[inside])) != set(map(tuple, detail + LOW)):
        raise ValueError("The fine coast grid does not cover the removed cells")
    grid["file"] = coarse.as_posix()
    scene["instances"].append({"prototype": len(scene["prototypes"])})
    scene["prototypes"].append({"file": fine.as_posix(), "maxLODLevel": 0})
    print("Verified replacement of", len(detail), "coastal vegetation cells", flush=True)


def prepare(refine=False):
    source = DETAIL / "scene-detail.json"
    if digest(source) != read(BASELINE / "capture.json")["manifest_sha256"]:
        raise ValueError("The selected M1 scene has changed since the Lambert reference was captured")
    scene = read(source)
    grids = [g for g in scene["prototypes"] if Path(g["file"]).name == "isCoastline.bin"]
    if len(grids) != 1:
        raise ValueError("Expected one isCoastline grid in scene-detail.json")
    # Keep the original prototype number, placement, LOD policy and all other grids.
    vegetation = ROOT / "grids/isCoastlineVegetation/isCoastlineVegetation.bin"
    for suffix in ("", ".vmat", ".meta"):
        Path(str(vegetation) + suffix).resolve(strict=True)
    grids[0]["file"] = vegetation.as_posix()
    if refine:
        add_refined_coast(scene, vegetation, grids[0])
    folder = Path(scene["ocean"]["directory"]).parent / "isCoastline"
    mesh = folder / "isCoastline_geometry_00001.ply"
    if digest(mesh) != digest(folder / "isCoastline_geometry_00002.ply"):
        raise ValueError("The two sand meshes differ. This preset assumes duplicate PBRT shapes.")
    scene["coast"] = {"file": mesh.as_posix(), "albedo": [0.59, 0.59, 0.61]}
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / MANIFEST, scene)
    shutil.copyfile(HERE / "open_hybrid.py", OUT / "open_hybrid.py")
    shutil.copyfile(__file__, OUT / "open_coast.py")
    print(OUT / "open_coast.py", flush=True)


def open_scene():
    # The exported launcher lives beside its manifest. Use the same graph,
    # camera and +2.75 EV preview as the original M1 forest comparison.
    runpy.run_path(str(HERE / "open_hybrid.py"), init_globals={
        "m": m, "moana_forest": True, "moana_subset": HERE / MANIFEST})
    ray = m.activeGraph.get_pass("Ray")
    ray.set_properties({"lambertDiffuse": True})
    if not ray.properties.get("lambertDiffuse"):
        raise RuntimeError("This RayMarchingPass does not support lambertDiffuse")
    return ray


def capture(folder, spp):
    packages = Path(os.getenv("MOANA_PACKAGES", "C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    sys.path.append(str(packages))
    dlls = os.add_dll_directory(str(packages / "numpy.libs"))
    import numpy as np

    start = time.perf_counter()
    m.ui = False
    ray = open_scene()
    graph = m.activeGraph
    graph.markOutput("Average.output")
    graph.markOutput("Ray.color")
    average = graph.get_pass("Average")

    def pixels(name):
        tex = graph.get_output(name)
        assert (tex.width, tex.height) == (1280, 540)
        image = tex.to_numpy().reshape(540, 1280, 4).copy()
        assert np.isfinite(image).all()
        return image

    # Match capture_refined.py, including its warm-up and first-hit frames.
    for _ in range(5):
        renderFrame()
    m.scene.camera = m.scene.cameras[0]
    ray.set_properties({"outputVoxelFootprint": True})
    for _ in range(3):
        renderFrame()
    cam = m.scene.camera
    assert cam.name == "M1 - Forest coast 1 to 1" and abs(cam.focalLength - 2100) < 1e-3
    assert abs(cam.aspectRatio - 1280/540) < 1e-5 and abs(cam.frameHeight - 24) < 1e-5
    diag = pixels("Ray.color")
    assert (diag[..., 2] >= 7).any()
    np.save(folder / "coast-diag.npy", diag)
    ray.set_properties({"outputVoxelFootprint": False})
    for _ in range(2):
        renderFrame()
    assert ray.properties["lambertDiffuse"]
    average.reset()
    loaded = time.perf_counter() - start
    start = time.perf_counter()
    for i in range(spp):
        if i % 128 == 0:
            (folder / "results.txt").write_text(f"rendering {i}/{spp}")
        renderFrame()
    image = pixels("Average.output")[..., :3]
    assert np.ptp(image) > .01
    np.save(folder / "coast.npy", image)
    write(folder / "capture.json", dict(
        spp=spp, view=cam.name, resolution=[1280, 540], focal_mm=cam.focalLength,
        load_seconds=loaded, render_seconds=time.perf_counter() - start,
        camera_sha256=digest(ROOT / "hybrid/forest.pyscene"), manifest_sha256=digest(HERE / MANIFEST),
        lambertDiffuse=True, source_sha256=digest(DETAIL / "scene-detail.json")))


def render(folder, spp):
    repo = HERE.parents[1]
    exe = repo / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
    folder.mkdir(exist_ok=True)
    env = dict(os.environ, MOANA_GRIDS=str(ROOT), FALCOR_DEVMODE="0",
               MOANA_COAST_CAPTURE=str(folder), MOANA_COAST_SPP=str(spp))
    progress = folder / "results.txt"
    progress.write_text("loading")
    with (folder / "stdout.log").open("wb") as log:
        run = subprocess.run([exe, "--headless", "--script", OUT / "open_coast.py",
                              "--logfile", folder / "mogwai.log"], cwd=repo, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
    if run.returncode or progress.read_text(encoding="utf-8") != "complete":
        raise RuntimeError(f"See {folder / 'stdout.log'}\n{progress.read_text(encoding='utf-8')}")
    manifest = read(OUT / MANIFEST)
    expected = [b"Coast mesh: 57700 triangles, albedo=", b"Ocean mesh: 15592264 triangles, eta=1.1",
                b"isCoastlineVegetation.bin",
                f"Loaded {len(manifest['prototypes'])} voxel prototypes and {len(manifest['instances'])} instances.".encode()]
    output = (folder / "stdout.log").read_bytes()
    expected.extend(Path(grid["file"]).name.encode("utf-8") for grid in manifest["prototypes"])
    if b"isCoastline.bin" in output or any(marker not in output for marker in expected):
        progress.write_text("Unexpected geometry. Check stdout.log")
        raise RuntimeError(f"Failed to verify loaded geometry in {folder / 'stdout.log'}")


def flip(folder):
    # Keep FLIP's native CSV paths. -b changes the reported test filename.
    default = Path.home() / "AppData/Local/Python/pythoncore-3.14-64/Scripts/flip.exe"
    cli = os.getenv("MOANA_FLIP") or shutil.which("flip.exe") or str(default)
    result = {}
    table = folder / "flip.csv"
    table.write_bytes(b"")
    for name, path in (("before", BASELINE), ("hybrid", folder)):
        maps = folder / ("flip-" + name)
        maps.mkdir(exist_ok=True)
        for ext in ("exr", "png"):
            reference = (M1 if ext == "exr" else folder) / ("pbrt-1024spp." + ext)
            subprocess.run([cli, "-r", reference, "-t", path / ("frame." + ext),
                            "-nexm", "-c", table.name, "-d", maps.name], cwd=folder, check=True)
            with table.open(newline="", encoding="utf-8") as stream:
                row = list(csv.DictReader(stream))[-1]
            if not Path(row["Test"]).samefile(path / ("frame." + ext)):
                raise ValueError("Unexpected FLIP test image")
            result[name + "_" + ext] = float(row["Mean"])
    return result


def report(folder, spp):
    import numpy as np
    from compare import M1_EXPOSURE, display, measure
    from reference import native, pfm

    capture_info = read(folder / "capture.json")
    if ((folder / "results.txt").read_text() != "complete" or capture_info["spp"] != spp
            or digest(OUT / MANIFEST) != capture_info["manifest_sha256"]):
        raise ValueError("Incomplete capture or mismatched hybrid manifest")
    previous = read(BASELINE / "capture.json")
    if (previous["camera_sha256"] != capture_info["camera_sha256"]
            or previous["manifest_sha256"] != capture_info["source_sha256"]):
        raise ValueError("M1 selection or camera differs from the original Lambert capture")
    frame = np.load(folder / "coast.npy")
    before = np.load(BASELINE / "coast.npy")
    ref = pfm(M1 / "pbrt-1024spp.pfm")
    assert frame.shape == before.shape == ref.shape == (540, 1280, 3)
    with (folder / "frame.pfm").open("wb") as stream:
        stream.write(b"PF\n1280 540\n-1.0\n")
        np.ascontiguousarray(frame[::-1], dtype="<f4").tofile(stream)
    subprocess.run([native.with_name("imgtool.exe"), "convert", "--outfile",
                    folder / "frame.exr", folder / "frame.pfm"], check=True)
    display(frame, exposure=M1_EXPOSURE).save(folder / "frame.png")
    display(ref, exposure=M1_EXPOSURE).save(folder / "pbrt-1024spp.png")
    boxes = {"全画面": (0, 0, 1280, 540), **REGIONS}

    def scores(a, b):
        return {k: measure(a[y:t, x:r], b[y:t, x:r]) for k, (x, y, r, t) in boxes.items()}

    statistics = dict(capture_info, exposure_EV=M1_EXPOSURE, regions=boxes,
                      before_vs_pbrt=scores(ref, before), hybrid_vs_pbrt=scores(ref, frame))
    if spp == 1024:
        statistics["flip_mean"] = flip(folder)
    write(folder / "metrics.json", statistics)

    def url(rgb):
        buf = io.BytesIO()
        display(rgb, exposure=M1_EXPOSURE).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    nav = ('<nav style="justify-content:flex-start;gap:24px"><a style="color:#c0eee6" href="compare.html">'
           '切换前后</a><a style="color:#c0eee6" href="pbrt.html">与 PBRT 对照</a></nav>')
    if spp == 1024:
        f = statistics["flip_mean"]
        nav += (f'<p>相对 PBRT 的全图平均误差　HDR-FLIP　{f["before_exr"]:.6f} → {f["hybrid_exr"]:.6f}'
                f'　 /　 LDR-FLIP　{f["before_png"]:.6f} → {f["hybrid_png"]:.6f}</p>')
        links = []
        for mode in ("hdr", "ldr"):
            for variant, label in (("before", "体素沙滩"), ("hybrid", "三角形沙滩")):
                maps = (folder / ("flip-" + variant)).glob(f"*.{mode}*.png")
                candidates = [p for p in maps if "exposure" not in p.name]
                if candidates:
                    path = max(candidates, key=lambda p: p.stat().st_mtime).relative_to(folder).as_posix()
                    links.append(f'<a style="color:#c0eee6" href="{path}">{label} {mode.upper()}-FLIP</a>')
        nav += '<p>误差图　' + '　 /　'.join(links) + '　 /　<a style="color:#c0eee6" href="flip.csv">统计 CSV</a></p>'
    for filename, left, label in (("compare.html", before, "Falcor 体素沙滩"), ("pbrt.html", ref, "PBRT 三角网格")):
        html = (HERE / "comparison.html").read_text(encoding="utf-8")
        html = html.replace("Moana 整岛", "Moana M1").replace("</header>", "</header>" + nav)
        # Open on the shore, with the slider crossing the waterline.
        html = html.replace("--cut:50%", "--cut:74%").replace('value="500"', 'value="740"')
        if spp != 1024:
            html = html.replace("1024 spp", f"左 1024 spp　 /　 右 {spp} spp 预览")
        html = html.replace("PBRT 三角网格", label).replace("PBRT v4 · 三角网格", label)
        html = html.replace("Falcor 相对 PBRT", "右图相对左图")
        regions = [dict(label=k, box=REGIONS.get(k), change=f"{100*(s['ratio_Y']-1):+.2f}%")
                   for k, s in scores(left, frame).items()]
        note = ("右图另将 M1 岸边的植被网格细化 8 倍。" if OUT.name == "refined" else "")
        fields = dict(width=1280, height=540, exposure=M1_EXPOSURE, regions=json.dumps(regions),
                      model="Falcor 三角形沙滩", view=label + "与混合渲染",
                      description="两侧均使用 Lambert 和折射率 1.1 的海面。右图保留体素植被，沙滩和水下地表使用原始三角网格。" + note,
                      pbrt=url(left), voxel=url(frame), difference=url(4*abs(frame-left)))
        for key, value in fields.items():
            html = html.replace("@@" + key + "@@", str(value))
        assert "@@" not in html
        (folder / filename).write_text(html, encoding="utf-8")
    print(folder / "compare.html")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spp", type=int, default=1024)
    parser.add_argument("--refine", action="store_true", help="Use the 8x finer M1 shore vegetation block")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.spp <= 1024:
        parser.error("The M1 accumulator supports 1 to 1024 samples")
    if args.refine:
        OUT = OUT / "refined"
    folder = OUT if args.spp == 1024 else OUT / f"preview-{args.spp}spp"
    if not args.report_only:
        prepare(args.refine)
        if args.prepare_only:
            return
        render(folder, args.spp)
    report(folder, args.spp)


if "m" in globals():
    if "MOANA_COAST_CAPTURE" in os.environ:
        destination = Path(os.environ["MOANA_COAST_CAPTURE"])
        progress = destination / "results.txt"
        try:
            capture(destination, int(os.environ["MOANA_COAST_SPP"]))
            progress.write_text("complete")
        except BaseException:
            progress.write_text(traceback.format_exc(), encoding="utf-8")
        exit()
    else:
        open_scene()
elif __name__ == "__main__":
    main()
