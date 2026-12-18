"""Compare 32-point samplers with archived references and the local flip.exe.

From the repository root in PowerShell
    & "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 scripts/moana_comparison/joint_visibility/projection_report.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

import evaluate as joint
import mask_report as previous
import transfer_report as transfer

ROOT = previous.CAPTURES / "moana-mask-projection"
VARIANTS = {"area": 0, "projection": 1, "mixed": 2, "off": 0}
PAIRS = (("area", "projection"), ("area", "mixed"), ("projection", "mixed"))
SCENES = {s: previous.SCENES[s] for s in ("original", "moana", "greasewood", "cypress")}


def capture(root, out, scene, tag, mode, ref):
    path = root / scene / "render" / f"{tag}-{mode}.npy"
    a = np.load(path, allow_pickle=False)[..., :3].astype(float)
    m = joint.read_json(path.with_suffix(".json"))
    assert m["scene"] == scene and m["light"] == tag and m["mode"] == mode, path
    assert m["seconds"] > 0 and m["samples"] == ref["samples"], path
    assert m["record_bytes"] == 68 and m["variant"] == VARIANTS[mode], path
    assert m["internalVisibilityMode"] == (2 if mode == "off" else 1), path
    assert np.isfinite(a).all() and a.ndim == 3, path
    info = dict(**transfer.provenance(path, out), seconds=m["seconds"], samples=m["samples"], capture=m)
    if mode in ("area", "off"):
        archive = "bvh" if mode == "area" else "off"
        old = previous.ROOT / scene / "render" / f"{tag}-{archive}.npy"
        old_meta = joint.read_json(old.with_suffix(".json"))
        assert all(old_meta[k] == m[k] for k in ("seed", "samples", "internalVisibilityMode")), old
        image = np.load(old, allow_pickle=False)[..., :3]
        assert image.shape == a.shape and np.isfinite(image).all(), old
        diff = a - image
        info.update(archive=transfer.provenance(old, out), archive_max=float(abs(diff).max()),
                    archive_rmse=float(np.sqrt(np.mean(diff**2))))
    return a, info


def measure_image(root, out, scene, tag, masks):
    folder = out / scene / tag
    folder.mkdir(parents=True, exist_ok=True)
    ref, source = previous.reference(scene, tag, masks, out)
    images, records, previews = {"ref": ref}, {"ref": source}, {}
    for k in VARIANTS:
        images[k], records[k] = capture(root, out, scene, tag, k, source)
        assert images[k].shape == ref.shape, (scene, tag, k)
    assert len({records[k]["capture"]["seed"] for k in VARIANTS}) == 1, (scene, tag)
    for k, a in images.items():
        previews[k] = {}
        for ev in (0, 2, 4):
            png = folder / (k + (".png" if ev == 0 else f"-ev{ev}.png"))
            Image.fromarray(transfer.aces(a, ev)).save(png)
            previews[k][str(ev)] = joint.export_preview(png)
    # Native resolution, including context outside the masks. The helper checks
    # the unquantized error map mean against the local CLI before ROI reduction.
    errors = {"ref": np.zeros(ref.shape[:2])}
    for k, error, mean, png in transfer.flip_maps(folder, VARIANTS, ref.shape[:2]):
        errors[k] = error
        records[k]["cli_flip"] = mean
        previews[k]["map"] = joint.export_preview(png)
    for k, a in images.items():
        regions = records[k]["regions"] = {}
        for name, mask in masks.items():
            r = regions[name] = joint.measure(a, ref, mask, errors[k])
            r.update(pixels=int(mask.sum()), rgb_rmse=float(np.sqrt(np.mean((a[mask]-ref[mask])**2))))
    changes = {}
    for before, after in PAIRS:
        pair = changes[before+"-"+after] = {}
        for name, mask in masks.items():
            x, y = (records[k]["regions"][name] for k in (before, after))
            d = pair[name] = {f: y[f]-x[f] for f in ("y", "mae", "flip")}
            d.update({f+"_decrease_pct": 100*(1-y[f]/x[f]) if x[f] else None for f in ("mae", "flip")})
            d["change_y_mae"] = float(abs((images[after][mask]-images[before][mask]) @ joint.LUMA).mean())
    print(f"{scene:11} {tag:7} FLIP", *(f"{k} {records[k]['regions']['subject']['flip']:.6f}" for k in VARIANTS))
    return records, changes, previews


def summarize(out, scenes):
    """Average per-image scores equally, keeping the black-ground control identifiable."""
    cases = [(s, t, row) for s, scene in scenes.items() for t, row in scene["lights"].items()]
    groups = {
        "all": [row for _, _, row in cases],
        "without_black": [row for _, t, row in cases if t != "black"],
        "pbrt": [row for _, _, row in cases if row["ref"]["renderer"] == "PBRT"],
        "mesh": [row for _, _, row in cases if row["ref"]["renderer"] == "Mesh PT"],
        **{s: list(g["lights"].values()) for s, g in scenes.items()},
    }
    result = {}
    rows = []
    for name, group in groups.items():
        result[name] = {}
        for region in ("subject", "full"):
            scores = result[name][region] = {}
            for mode in ("ref", *VARIANTS):
                v = [g[mode]["regions"][region] for g in group]
                mean = scores[mode] = {k: float(np.mean([r[k] for r in v])) for k in previous.FIELDS}
                mean.update(views=len(group), abs_diff_pct=float(np.mean([abs(r["diff_pct"]) for r in v])),
                            seconds=float(np.mean([g[mode]["seconds"] for g in group])),
                            median_seconds=float(np.median([g[mode]["seconds"] for g in group])))
                for field in ("mae", "flip"):
                    deltas = np.array([r[field]-g["area"]["regions"][region][field] for r, g in zip(v, group)])
                    valid = mode != "ref"
                    mean["delta_"+field] = float(deltas.mean()) if valid else None
                    mean[field+"_lower_vs_area"] = int((deltas < 0).sum()) if valid else None
                    mean[field+"_higher_vs_area"] = int((deltas > 0).sum()) if valid else None
                rows.append(dict(group=name, region=region, mode=mode, **mean))
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def build(root=ROOT):
    out = root / "report"
    report = dict(modes=list(VARIANTS), scenes={}, flip=dict(
        executable=str(joint.CLI), ppd=joint.PPD, encoding="ACES fitted + 8-bit sRGB at 0 EV", verify_atol=2.e-6))
    graphics = {}
    for scene, tags in SCENES.items():
        masks, about = previous.areas(scene, out)
        h, w = masks["subject"].shape
        record = report["scenes"][scene] = dict(width=w, height=h, mask=about, lights={}, deltas={})
        art = graphics[scene] = dict(areas={k: np.flatnonzero(m).tolist() for k, m in masks.items() if k != "full"})
        for tag in tags:
            record["lights"][tag], record["deltas"][tag], art[tag] = measure_image(root, out, scene, tag, masks)
    previous.tables(out, report["scenes"])
    report["summary"] = summarize(out, report["scenes"])
    diagnostic = root / "diagnostics"
    report["bakes"] = {scene: joint.read_json(root / scene / "bake/verified.json") for scene in SCENES}
    if (diagnostic / "conditional.csv").is_file():
        report["conditional"] = {scene: [] for scene in SCENES}
        with (diagnostic / "conditional.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                scene = row.pop("scene")
                band = row.pop("pair_degrees")
                report["conditional"][scene].append(dict(band=band, **{k: float(v) for k, v in row.items()}))
    if (diagnostic / "stats.json").is_file() and (diagnostic / "angles.csv").is_file():
        report["support"] = joint.read_json(diagnostic / "stats.json")
        with (diagnostic / "angles.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                record = report["support"][row["scene"]][row["variant"]]
                record[row["view_degrees"]] = {k: float(v) for k, v in row.items() if k.startswith("lerp_")}
        for scene in SCENES:
            for mode in ("area", "projection", "mixed"):
                d = report["support"][scene][mode]
                for angle in ("0-45", "45-90"):
                    assert 0 <= d[angle]["lerp_fallback_weight"] <= d[angle]["lerp_weak_weight"] + 1e-10
    report["archive_max_rmse"] = {k: max(row[k]["archive_rmse"] for s in report["scenes"].values()
                                          for row in s["lights"].values()) for k in ("area", "off")}
    (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    page = Path(__file__).with_name("projection_view.html").read_text(encoding="utf-8")
    for key, data in (("__RESULT__", report), ("__GRAPHICS__", graphics)):
        page = page.replace(key, json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (out / "compare.html").write_text(page, encoding="utf-8")
    print("Archive RGB RMSE maxima", report["archive_max_rmse"])
    print(out)


if __name__ == "__main__":
    build()
