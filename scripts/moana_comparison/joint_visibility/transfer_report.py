"""Measure the transfer experiment with archived linear references and local flip.exe.

PowerShell
    & "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -X utf8 scripts/moana_comparison/joint_visibility/transfer_report.py
Use --check-controls for an isolated reference/FLIP replay on the two archived tree studies.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

import flip_evaluator
import numpy as np
import OpenEXR
from PIL import Image

from evaluate import CLI, LUMA, PPD, display, export_preview, measure, read_json

SCRIPT = Path(__file__).resolve().parent
CAPTURES = SCRIPT.parents[2] / "captures"
TREES = CAPTURES / "Falcor-area-visibility"
ROOT = CAPTURES / "moana-transfer"
OUT = ROOT / "report"
SCENES = {"greasewood": ("project", "side", "back"), "cypress": ("project", "side", "back"),
          "moana": ("normal","black")}
MODES = ("off", "mask", "ratio", "raw", "exp", "shared")


def exr(path):
    f = OpenEXR.File(str(path))
    return f.channels()["RGB"].pixels.copy(), f.header()


def provenance(path, out):
    return dict(file=os.path.relpath(path, out).replace("\\", "/"),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def mask_for(scene, out):
    if scene == "greasewood":
        # The path to build/greasewood-di/64/mesh-pt/coverage.npy in the archived
        # control has expired. The parallel opaque white-background PT capture
        # reproduces both the recorded count and the recorded Y under all lights.
        path = CAPTURES / "di-comparison/Greasewood/64/path_tracer.exr"
        mask = (exr(path)[0] != 1.).any(axis=-1)
        rule = "Opaque white-background Mesh PT, any RGB component != 1"
    elif scene == "cypress":
        path = CAPTURES / "di-comparison/JapaneseCypress/64/settings/mesh-coverage.npy"
        mask = np.load(path, allow_pickle=False) > 0.
        rule = "Mesh PT primary-ray coverage > 0"
    else:
        path = ROOT / "moana/cluster-pb-black.exr"
        rgb, h = exr(path)
        np.testing.assert_array_equal(h["dataWindow"], [[864,224],[991,319]])
        assert h["samplesPerPixel"] == 512
        mask = (rgb.astype(float) @ LUMA) > .005
        rule = "Black-ground PBRT Y > 0.005"
    assert 0 < mask.sum() < mask.size
    folder = out / scene
    folder.mkdir(exist_ok=True, parents=True)
    Image.fromarray(mask.astype(np.uint8)*255).save(folder / "mask.png")
    return mask, dict(rule=rule, count=int(mask.sum()), **provenance(path, out))


def reference(scene, light, mask, out):
    if scene == "moana":
        path = ROOT / "moana" / f"cluster-pb-{light}.exr"
        a, h = exr(path)
        np.testing.assert_array_equal(h["dataWindow"], [[864,224],[991,319]])
        np.testing.assert_array_equal(h["displayWindow"], [[0,0],[1279,539]])
        _, control = exr(ROOT / "moana/cluster-pb-black.exr")
        for k in ("worldToCamera", "worldToNDC"):
            np.testing.assert_allclose(h[k], control[k], atol=1.e-6)
        assert h["samplesPerPixel"] == 512
        info = dict(renderer="PBRT", samples=512, seconds=h["renderTimeSeconds"],
                    crop=[864,224,128,96], **provenance(path,out))
    else:
        folder = TREES / (scene+"-64") / light
        path = folder / "ref.exr"
        a, _ = exr(path)
        ctrl = read_json(folder / "control.json")
        config, ref = ctrl["metrics"], ctrl["passes"]["ref"]
        packed = io.BytesIO()
        np.save(packed, a)
        assert hashlib.sha256(packed.getvalue()).hexdigest() == ref["hash"]
        assert config["spp"] == 1024 and config["resolution"] == 64 and config["mode"] == "DI"
        assert ref["pass_properties"]["maxSurfaceBounces"] == 0
        assert not ref["useEnv"] and ref["light_count"] == 1
        np.testing.assert_allclose(ref["intensity"], [np.pi]*3, atol=1.e-6)
        assert mask.sum() == config["coverage_pixels"], scene
        np.testing.assert_allclose((a[mask]@LUMA).mean(), config["mean_y_pt"], rtol=1e-11)
        cam = ref["camera"]
        v = np.subtract(cam["position"],cam["target"])
        angle = np.degrees(np.arccos(-np.dot(ref["direction"], v)/np.linalg.norm(v)))
        info = dict(renderer="Mesh PT", samples=1024, seconds=ref["seconds"],
                    camera=cam, direction=ref["direction"], angle=float(angle),
                    intensity=ref["intensity"], **provenance(path,out))
    assert a.shape == mask.shape+(3,) and np.isfinite(a).all()
    return a.astype(float), info


def variant(scene, light, mode, check, ref, out):
    if check:
        path = TREES / (scene+"-64") / light / (mode+".exr")
        a = exr(path)[0]
        t = dict(seconds=None, samples=1024)
    else:
        path = ROOT / scene / "render" / f"{light}-{mode}.npy"
        a = np.load(path, allow_pickle=False)[...,:3]
        t = read_json(path.with_suffix(".json"))
        assert t["seconds"] > 0 and t["samples"] == ref["samples"], (path,t)
        assert t["light"] == light and t["mode"] == mode
        if "round_seconds" in t:
            np.testing.assert_allclose(t["seconds"], np.median(t["round_seconds"]), rtol=1.e-5)
    assert a.ndim == 3 and a.shape[2] == 3 and np.isfinite(a).all(), path
    info = dict(**provenance(path, out), seconds=t["seconds"], samples=t["samples"], capture=t)
    if scene != "moana" and mode in ("off", "mask", "ratio"):
        old = exr(TREES / (scene+"-64") / light / (mode+".exr"))[0]
        info["old_rmse"] = float(np.sqrt(np.mean((a.astype(float)-old)**2)))
        # Both current and archived comparison images use black backgrounds.
        # The auxiliary white render is used only to recover a foreground mask.
        assert a[np.ix_([0,-1],[0,-1])].max() < 1.e-6, f"Check background for {path}"
    return a.astype(float), info


def aces(rgb, ev=0):
    x = np.maximum(rgb * (2.0**ev), 0.)
    return display(x*(2.51*x+.03) / (x*(2.43*x+.59)+.14))


def flip_maps(folder, modes, shape):
    table = folder / "flip.csv"
    table.write_bytes(b"")
    cmd = [str(CLI), "-r", "ref.png", "-t", *[k+".png" for k in modes],
           "-ppd", str(PPD), "-c", table.name]
    proc = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    (folder/"flip.log").write_text(subprocess.list2cmdline(cmd)+"\n"+proc.stdout+proc.stderr, encoding="utf-8")
    proc.check_returncode()
    with table.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["Test"] for r in rows] == [k+".png" for k in modes]
    for mode, row in zip(modes, rows):
        assert row["Reference"] == "ref.png"
        err, mean, params = flip_evaluator.evaluate(
            str(folder/"ref.png"),str(folder/row["Test"]), "LDR", applyMagma=False,
            parameters={"ppd":float(PPD)})
        assert np.isfinite(err).all() and abs(params["ppd"]-PPD) < 1.e-6
        pooled = float(row["Mean"])
        # Reduce a raw error map from the same library, never its magma PNG.
        np.testing.assert_allclose([mean,err.mean(dtype=float)], pooled, atol=2.e-6, rtol=0)
        yield mode, err.reshape(shape), pooled, folder / f"flip.ref.{mode}.{PPD}ppd.ldr.png"


def evaluate(scene, light, fg, out, check, modes):
    folder = out / scene / light
    folder.mkdir(parents=True,exist_ok=True)
    ref, info = reference(scene,light,fg,out)
    areas = {"subject":fg,"full":np.ones_like(fg)}
    if scene == "moana":
        normal = exr(ROOT/"moana/cluster-pb-normal.exr")[0].astype(float)
        black = exr(ROOT/"moana/cluster-pb-black.exr")[0]
        # The bright ground can dominate partially covered pixels. A second,
        # reference-only ROI limits the absolute change when darkening it.
        areas["core"] = fg & (np.abs((normal-black)@LUMA) < .02)
        assert areas["core"].any()
    images, records, previews = {"ref":ref}, {"ref":info}, {}
    for k in modes:
        images[k], records[k] = variant(scene,light,k,check,info,out)
        assert images[k].shape == ref.shape, (scene,light,k)
    for k,a in images.items():
        previews[k] = {}
        for ev in (0,2,4):
            path = folder / (k+(".png" if ev == 0 else f"-ev{ev}.png"))
            pixels = aces(a,ev)
            if scene != "moana" and k == "ref":
                with Image.open(TREES / (scene+"-64") / light / path.name) as old:
                    np.testing.assert_array_equal(pixels, np.asarray(old.convert("RGB")))
            Image.fromarray(pixels).save(path)
            previews[k][str(ev)] = export_preview(path)
    errors = {"ref": np.zeros(fg.shape)}
    for mode, err, pooled, path in flip_maps(folder,modes,fg.shape):
        errors[mode] = err
        records[mode]["cli_flip"] = pooled
        previews[mode]["map"] = export_preview(path)
    for k,a in images.items():
        regions = records[k]["regions"] = {}
        for name,m in areas.items():
            val = regions[name] = measure(a,ref,m,errors[k])
            val["pixels"] = int(m.sum())
            val["rgb_rmse"] = float(np.sqrt(np.mean((a[m]-ref[m])**2)))
            if "raw" in images:
                val["raw_mae"] = float(np.mean(abs((a[m]-images["raw"][m]) @ LUMA)))
    print(f"{scene:10} {light:7} {fg.sum():4} px |", " ".join(
        f"{k} {records[k]['regions']['subject']['flip']:.5f}" for k in modes))
    return records, previews, areas


def export_csv(out, all_data):
    fields = ["y","diff_pct","mae","rgb_mae","rgb_rmse","flip","raw_mae"]
    with (out/"metrics.csv").open("w", encoding="utf-8-sig",newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["scene","light","mode","region","pixels",*fields,"seconds","samples","old_rmse"])
        for scene, data in all_data.items():
            for light, group in data["lights"].items():
                for mode, record in group.items():
                    for name, values in record["regions"].items():
                        w.writerow([scene,light,mode,name,values["pixels"],*[values.get(f) for f in fields],
                                    record["seconds"],record["samples"],record.get("old_rmse")])


def build(check):
    out = OUT / "check-controls" if check else OUT
    modes = MODES[:3] if check else MODES
    result = dict(check=check, modes=modes, scenes={}, flip=dict(
        executable=str(CLI), ppd=PPD, curve="ACES fitted + 8-bit sRGB, 0 EV", verify_atol=2.e-6))
    graphics = {}
    for scene,lights in SCENES.items():
        if check and scene=="moana":
            continue
        fg, source = mask_for(scene,out)
        data = result["scenes"][scene] = dict(width=fg.shape[1],height=fg.shape[0],mask=source,lights={})
        if not check:
            fit = ROOT / scene / "fit"
            stats = read_json(fit / "stats.json")
            lut = (fit / "lut.f16").read_bytes()
            assert lut == (CAPTURES / "moana-joint/fit/lut.f16").read_bytes()
            assert hashlib.sha256(lut).hexdigest() == stats["frozen_lut_sha256"]
            data["fit"] = stats
        graphics[scene] = {}
        for key in lights:
            data["lights"][key], graphics[scene][key], areas = evaluate(scene,key,fg,out,check,modes)
        graphics[scene]["areas"] = {k:np.flatnonzero(v).tolist() for k,v in areas.items() if k!="full"}
    export_csv(out,result["scenes"])
    (out/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False), encoding="utf8")
    page = (SCRIPT/"transfer_view.html").read_text(encoding="utf-8")
    page = page.replace("__RESULT__",json.dumps(result,ensure_ascii=False,separators=(",",":")))
    page = page.replace("__GRAPHICS__",json.dumps(graphics,separators=(",",":")))
    (out/"compare.html").write_text(page, encoding="utf-8")
    print(out/"compare.html")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-controls", action="store_true")
    build(p.parse_args().check_controls)
