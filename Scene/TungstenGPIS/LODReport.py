"""Build a self-contained visual report from the GPIS LOD measurements."""
import base64
import csv
import json
import math
from pathlib import Path

import numpy as np

from ValidateGPISLOD import LOD_DIR, METHODS


def read_scene(name):
    base = LOD_DIR / name
    stats = json.loads((base / "storage.json").read_text(encoding="utf-8"))
    assets = {(a["level"], a["method"]): a for a in stats["assets"]}
    data = {}
    settings = None
    for folder in ("validation", "projection"):
        if folder == "projection" and all(f"L{i}-project" in data for i in range(1, 5)):
            break
        root = base / folder
        if not (root / "metrics.json").is_file():
            continue
        doc = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        key = {k: doc[k] for k in ("scene", "samples", "frames", "width", "height", "settings")}
        if settings is None:
            settings = key
        elif settings != key:
            raise ValueError("Measurement settings differ between runs")
        for row in doc["rows"]:
            label = row["label"]
            # A separate projection-only run can use an identical reference.
            if label in data:
                if set(row) != set(data[label]["metrics"]) or any(
                    row[k] != data[label]["metrics"][k] for k in row if not k.endswith("_ms")
                ):
                    raise ValueError(f"Conflicting measurements for {label}")
                continue
            asset = assets[row["level"], row["method"] if row["level"] else "source"]
            if asset["file_bytes"] != row["bytes"]:
                raise ValueError(f"Storage check is out of date for {label}")
            with np.load(root / (label + ".npz")) as raw:
                coverage = np.rint(255 * raw["coverage"]).astype(np.uint8).tobytes()
            def image_data(suffix):
                return base64.b64encode((root / (label + suffix + ".png")).read_bytes()).decode("ascii")
            data[label] = dict(metrics=row, lit=image_data(""), normals=image_data("-normals"),
                               coverage=base64.b64encode(coverage).decode("ascii"))
    for label, item in data.items():
        row = item["metrics"]
        asset = assets[row["level"], row["method"] if row["level"] else "source"]
        mse = row["coverage_split_mse"]
        row.update(texture_mib=asset["texture_bytes"] / 2**20,
                   split_rms_pp=100 * math.sqrt(max(mse, 0)) if mse is not None else None,
                   grid=" + ".join("×".join(map(str, o["size"]["mean"])) for o in asset["objects"]),
                   ell_min=min(o["ranges"]["ell"][0] for o in asset["objects"]),
                   ell_max=max(o["ranges"]["ell"][1] for o in asset["objects"]))
    order = ["L0", "L0-noise"] + [f"L{level}-{m}" for level in range(1, 5) for m in METHODS]
    return dict(settings=settings, rows={label: data[label] for label in order})


def main():
    results = {name: read_scene(name) for name in ("DragonGPIS", "ChessSet")}
    template = Path(__file__).with_name("LODReport.html").read_text(encoding="utf-8")
    output = LOD_DIR / "report.html"
    output.write_text(template.replace("/*LOD_DATA*/", json.dumps(results, allow_nan=False)), encoding="utf-8")
    with open(LOD_DIR / "metrics.csv", "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scene", *results["ChessSet"]["rows"]["L0"]["metrics"]])
        writer.writeheader()
        for scene, result in results.items():
            for entry in result["rows"].values():
                writer.writerow(dict(scene=scene, **entry["metrics"]))
    print(output)


if __name__ == "__main__":
    main()
