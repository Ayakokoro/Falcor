"""Measure raster vs same-point BVH vs BVH re-selection, using the local FLIP CLI.

From the repository root with PowerShell
    & "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 scripts/moana_comparison/joint_visibility/mask_report.py

--check-controls reads only previous captures and verifies the reference masks,
linear measurements and FLIP in a separate controls/ directory. --skip-black
omits the new Moana black-ground control if that capture was not requested.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

import evaluate as joint
import transfer_report as transfer

SCRIPT = Path(__file__).resolve().parent
CAPTURES = SCRIPT.parents[2] / "captures"
ROOT = CAPTURES / "moana-mask-bvh"
SCENES = {"original": joint.LIGHTS, **transfer.SCENES}
MAIN = ("off", "mask", "paired", "bvh")
STEPS = (("mask", "paired"), ("paired", "bvh"), ("mask", "bvh"))
FIELDS = ("y", "diff_pct", "mae", "flip", "rgb_mae", "rgb_rmse")


def areas(scene, out):
    """Use fixed, reference-only regions from the two earlier experiments."""
    folder = out / scene
    folder.mkdir(exist_ok=True, parents=True)
    if scene == "original":
        old, _ = joint.build_masks()
        fg = old["shrubs"]
        info = dict(rule="Black-ground PBRT Y > 0.005", count=int(fg.sum()),
                    **transfer.provenance(joint.OLD/"cluster-pb-black.exr", out))
        masks = {"subject":fg, "full":old["frame"], "centers":old["centers"]}
    else:
        fg, info = transfer.mask_for(scene, out)
        masks = {"subject":fg, "full":np.ones_like(fg)}
        if scene == "moana":
            normal, black = [transfer.exr(transfer.ROOT / "moana" / f"cluster-pb-{kind}.exr")[0]
                             for kind in ("normal","black")]
            masks["core"] = fg & (np.abs((normal.astype(float)-black) @ joint.LUMA) < .02)
    for name, mask in masks.items():
        assert mask.sum() > 0
        if name != "full":
            Image.fromarray(np.uint8(mask)*255).save(folder / (name+".png"))
    return masks, info


def reference(scene, tag, masks, out):
    if scene != "original":
        return transfer.reference(scene, tag, masks["subject"], out)
    path = joint.OLD/"cluster-pb-normal.exr" if tag == "normal" else joint.ROOT/"light"/f"pbrt-{tag}.exr"
    rgb, h = joint.read_exr(path)
    _, camera = joint.read_exr(joint.OLD/"cluster-pb-black.exr")
    for key in ("worldToCamera","worldToNDC"):
        np.testing.assert_allclose(h[key], camera[key], rtol=1.e-6, atol=1.e-6)
    angles = joint.read_json(joint.ROOT/"light/lights.json")["angles_deg"]
    return rgb, dict(renderer="PBRT",samples=h["samplesPerPixel"],seconds=h["renderTimeSeconds"],
                     crop=[736,352,128,96], angle=angles.get(tag), **transfer.provenance(path,out))


def archived_path(scene, tag, key):
    folder = joint.ROOT/"timed" if scene == "original" else transfer.ROOT/scene/"render"
    return folder/f"{tag}-{key}.npy"


def variant(scene, tag, key, ref, out, check):
    historical = check or key == "exp"
    path = archived_path(scene,tag,key) if historical else ROOT/scene/"render"/f"{tag}-{key}.npy"
    a = np.load(path,allow_pickle=False)[...,:3].astype(float)
    meta = joint.read_json(path.with_suffix(".json"))
    assert meta["seconds"] > 0 and meta["samples"] == ref["samples"], path
    assert meta["mode"] == key and meta["light"] == tag, path
    if not historical:
        assert meta["scene"] == scene and meta["record_bytes"] == 68, path
        assert meta["internalVisibilityMode"] == (2 if key=="off" else 1), path
        assert meta["variant"] == {"off":0,"mask":0,"paired":1,"bvh":2}[key], path
    assert np.isfinite(a).all() and a.ndim == 3, path
    info = dict(**transfer.provenance(path,out), samples=meta["samples"],
                seconds=meta["seconds"] if not historical else None, archived=historical, capture=meta)
    if not historical and key in ("off","mask"):
        old = np.load(archived_path(scene,tag,key),allow_pickle=False)[...,:3]
        info["archive_rmse"] = float(np.sqrt(np.mean((a-old)**2)))
        np.testing.assert_allclose(info["archive_rmse"],meta["control_rmse"],rtol=1.e-5,atol=1.e-9)
    return a, info


def evaluate(scene, tag, masks, out, keys, check):
    folder = out / scene / tag
    folder.mkdir(exist_ok=True,parents=True)
    ref, source = reference(scene,tag,masks,out)
    images, data, pictures = {"ref":ref}, {"ref":source}, {}
    for k in keys:
        images[k], data[k] = variant(scene,tag,k,source,out,check)
        assert images[k].shape == ref.shape
    seeds = {d["capture"]["seed"] for d in data.values()
             if "capture" in d and not d["archived"] and "seed" in d["capture"]}
    assert len(seeds) <= 1, f"Mismatched rendering seeds for {scene}/{tag}"
    for k,a in images.items():
        pictures[k] = {}
        for ev in (0,2,4):
            path = folder/(k+(".png" if ev == 0 else f"-ev{ev}.png"))
            Image.fromarray(transfer.aces(a,ev)).save(path)
            pictures[k][str(ev)] = joint.export_preview(path)
    # Compute FLIP on the full native image before selecting any pixels.
    errors = {"ref":np.zeros(ref.shape[:2])}
    for k, err, mean, path in transfer.flip_maps(folder,keys,ref.shape[:2]):
        errors[k] = err
        data[k]["cli_flip"] = mean
        pictures[k]["map"] = joint.export_preview(path)
    for k,a in images.items():
        row = data[k]["regions"] = {}
        for name,mask in masks.items():
            vals = row[name] = joint.measure(a,ref,mask,errors[k])
            vals["pixels"] = int(mask.sum())
            vals["rgb_rmse"] = float(np.sqrt(np.mean((a[mask]-ref[mask])**2)))
    if check:
        if scene == "original":
            previous = joint.read_json(joint.HERE/"metrics.json")["lights"][tag]
            for k in keys:
                for name, old in (("subject","shrubs"),("centers","centers"),("full","frame")):
                    for field in ("y","mae"):
                        np.testing.assert_allclose(data[k]["regions"][name][field],
                                                   previous[k]["regions"][old][field], atol=1.e-9)
        else:
            previous = joint.read_json(transfer.OUT/"metrics.json")["scenes"][scene]["lights"][tag]
            for k in keys:
                for name in masks:
                    for field in ("y","mae","flip"):
                        np.testing.assert_allclose(data[k]["regions"][name][field],
                                                   previous[k]["regions"][name][field], atol=2.e-6)
    changes = {}
    if not check:
        for before, after in STEPS:
            diff = changes[before+"-"+after] = {}
            for name, mask in masks.items():
                p,q = (data[k]["regions"][name] for k in (before,after))
                vals = diff[name] = {field:q[field]-p[field] for field in ("y","mae","flip")}
                vals.update({field+"_decrease_pct":100*(1-q[field]/p[field]) if p[field] else None
                             for field in ("mae","flip")})
                vals["change_y_mae"] = float(np.mean(abs((images[after][mask]-images[before][mask])@joint.LUMA)))
    print(f"{scene:11} {tag:7} {masks['subject'].sum():4}px FLIP", " ".join(
          f"{k} {data[k]['regions']['subject']['flip']:.6f}" for k in keys))
    return data, changes, pictures


def tables(out, records):
    with (out/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scene","light","mode","region","pixels",*FIELDS,"seconds","samples","archived","archive_rmse"])
        for scene, item in records.items():
            for tag, group in item["lights"].items():
                for k, row in group.items():
                    for name, vals in row["regions"].items():
                        wr.writerow([scene,tag,k,name,vals["pixels"],*[vals[x] for x in FIELDS],row["seconds"],
                                     row["samples"],row.get("archived",False),row.get("archive_rmse")])
    with (out/"deltas.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scene","light","before","after","region","delta_y","delta_mae","delta_flip",
                     "mae_decrease_pct","flip_decrease_pct","change_y_mae"])
        for scene, item in records.items():
            for tag, steps in item["deltas"].items():
                for pair, areas in steps.items():
                    for name, vals in areas.items():
                        wr.writerow([scene,tag,*pair.split("-"),name,*(vals[field] for field in
                                    ("y","mae","flip","mae_decrease_pct","flip_decrease_pct","change_y_mae"))])


def build(check, skip_black):
    out = ROOT / "report"
    if check:
        out = out / "controls"
    keys = ("off","mask","exp") if check else (*MAIN,"exp")
    report = dict(check=check, modes=keys, scenes={}, flip=dict(
        executable=str(joint.CLI), ppd=joint.PPD, encoding="ACES fitted + 8-bit sRGB at 0 EV",verify_atol=2.e-6))
    previews = {}
    for scene, tags in SCENES.items():
        masks, about = areas(scene,out)
        h,w = masks["subject"].shape
        entry = report["scenes"][scene] = dict(width=w,height=h,mask=about,lights={},deltas={})
        screens = previews[scene] = dict(areas={k:np.flatnonzero(m).tolist() for k,m in masks.items() if k!="full"})
        for tag in tags:
            if skip_black and tag == "black":
                continue
            entry["lights"][tag],entry["deltas"][tag],screens[tag] = evaluate(scene,tag,masks,out,keys,check)
    diagnostics = ROOT/"diagnostics/stats.json"
    if not check and diagnostics.is_file():
        report["bits"] = joint.read_json(diagnostics)
    tables(out, report["scenes"])
    (out/"metrics.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    if not check:
        page = (SCRIPT/"mask_view.html").read_text(encoding="utf-8")
        page = page.replace("__RESULT__",json.dumps(report,ensure_ascii=False,separators=(",",":")))
        page = page.replace("__GRAPHICS__",json.dumps(previews,separators=(",",":")))
        (out/"compare.html").write_text(page,encoding="utf-8")
    print(out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-controls",action="store_true")
    p.add_argument("--skip-black",action="store_true")
    args = p.parse_args()
    build(args.check_controls,args.skip_black)
