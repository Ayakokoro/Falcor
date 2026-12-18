"""Measure convergence against a common, independent PBRT render per crop.

Run spp_pbrt.py and spp_falcor.py first, then (from the repository root)
    & "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 scripts/moana_comparison/joint_visibility/spp_report.py
"""
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

import evaluate as joint
import mask_report
import transfer_report as transfer


ROOT = mask_report.CAPTURES / "moana-spp"
OUT = ROOT / "report"
CASES = ("original", "moana")
METHODS = ("pbrt", "32", "128", "512")
SPPS = tuple(2**i for i in range(10))
METRICS = ("flip", "mae", "rmse", "bias_y")


def save_table(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def preview_box(mask):
    y, x = np.where(mask)
    side = min(min(mask.shape), int(max(np.ptp(y), np.ptp(x))) + 7)
    def start(a, n):
        return int(np.clip((a.min()+a.max()+1-side)//2, 0, n-side))
    left, top = start(x, mask.shape[1]), start(y, mask.shape[0])
    return (left, top, left+side, top+side)


def save_image(rgb, path, box=None):
    image = Image.fromarray(transfer.aces(rgb))
    image.save(path)
    if box is not None:
        stream = io.BytesIO()
        image.crop(box).save(stream, format="PNG")
        return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def compare_case(scene, rows, trials, endpoints):
    root = ROOT / scene
    assert (root / "falcor/status.txt").read_text() == "ok"
    frames = joint.read_json(root / "falcor/frames.json")
    assert {f["mask_points"] for f in frames if f.get("blocks") == [512]*8} == {32,128,512}
    masks, info = mask_report.areas(scene, OUT)
    masks = {k: masks[k] for k in ("subject", "full")}
    box = preview_box(masks["subject"])
    ref_path = root / "pbrt/ref.exr"
    ref, h = transfer.exr(ref_path)
    ref = ref.astype(float)
    assert h["samplesPerPixel"] == 4096 and np.isfinite(ref).all()
    x, y = (736, 352) if scene == "original" else (864, 224)
    np.testing.assert_array_equal(h["dataWindow"], [[x,y],[x+127,y+95]])
    assert ref.shape == (96,128,3)
    info.update(preview_box=box, reference=transfer.provenance(ref_path, OUT))
    previews = {m: {} for m in METHODS}
    for spp in (*SPPS, 4096):
        folder = OUT / scene / str(spp)
        folder.mkdir(exist_ok=True, parents=True)
        previews["ref"] = save_image(ref, folder / "ref.png", box)
        endpoint = spp == 4096
        methods = METHODS[1:] if endpoint else METHODS
        indices = (3,) if endpoint else (0,1,2)
        images = {}
        for m in methods:
            for i in indices:
                key = f"v{m}_{i}"
                if m == "pbrt":
                    a, hdr = transfer.exr(root / "pbrt" / f"{i}-{spp}.exr")
                    assert hdr["samplesPerPixel"] == spp
                    for k in ("worldToCamera", "worldToNDC", "dataWindow", "displayWindow"):
                        np.testing.assert_array_equal(hdr[k], h[k])
                else:
                    a = np.load(root / "falcor" / f"{m}-{i}-{spp}.npy", allow_pickle=False)
                assert a.shape == ref.shape and np.isfinite(a).all()
                a = a.astype(float)
                images[key] = a
                uri = save_image(a, folder / (key + ".png"), box if i == 0 else None)
                if uri:
                    previews[m][str(spp)] = uri
        # Compute LDR-FLIP over the entire native crop before applying either mask.
        maps = {k: err for k, err, _, _ in transfer.flip_maps(folder, list(images), ref.shape[:2])}
        for m in methods:
            keys = [f"v{m}_{i}" for i in indices]
            delta = np.stack([(images[k]-ref) @ joint.LUMA for k in keys])
            if not endpoint:
                for i in indices:
                    assert all(not np.array_equal(delta[i], delta[j]) for j in range(i))
            for region, mask in masks.items():
                meta = dict(scene=scene, method=m, region=region, spp=spp, pixels=int(mask.sum()))
                values = []
                for i, k, d in zip(indices, keys, delta[:,mask]):
                    metrics = dict(flip=float(maps[k][mask].mean(dtype=float)),
                                   mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d*d).mean())),
                                   bias_y=float(d.mean()))
                    values.append(metrics)
                    (endpoints if endpoint else trials).append(dict(**meta, trial=i, **metrics))
                if not endpoint:
                    row = dict(**meta)
                    for field in METRICS:
                        v = [r[field] for r in values]
                        row[field] = float(np.mean(v))
                        row[field+"_sd"] = float(np.std(v, ddof=1))
                    row["noise"] = float(np.sqrt(delta[:,mask].var(axis=0,ddof=1).mean()))
                    rows.append(row)
        print(scene, spp, "spp", flush=True)
    return previews, info


def crossings(rows):
    for scene in CASES:
        for region in ("subject", "full"):
            for m in METHODS:
                curve = [r for r in rows if (r["scene"],r["region"],r["method"]) == (scene,region,m)]
                assert tuple(r["spp"] for r in curve) == SPPS
                for limit in (.40, .35, .30, .25, .20, .175, .15, .125, .10, .05):
                    first = next((spp for j,spp in enumerate(SPPS)
                                  if all(r["flip"] <= limit for r in curve[j:])), None)
                    yield dict(scene=scene, region=region, method=m, max_flip=limit, spp=first)


def main():
    rows, trials, endpoints = [], [], []
    images, scenes = {}, {}
    for scene in CASES:
        images[scene], scenes[scene] = compare_case(scene, rows, trials, endpoints)
    save_table("metrics.csv", rows)
    save_table("seeds.csv", trials)
    save_table("endpoint.csv", endpoints)
    save_table("crossings.csv", list(crossings(rows)))
    metrics = dict(scenes=scenes, rows=rows, endpoints=endpoints, ppd=joint.PPD)
    (OUT / "metrics.json").write_text(json.dumps(metrics, allow_nan=False, indent=2), encoding="utf8")
    html = Path(__file__).with_name("spp_view.html").read_text(encoding="utf8")
    assert html.count("__DATA__") == 1
    data = json.dumps(dict(rows=rows, images=images, endpoints=endpoints), allow_nan=False, separators=(",",":"))
    (OUT / "compare.html").write_text(html.replace("__DATA__", data), encoding="utf8")


if __name__ == "__main__":
    main()
