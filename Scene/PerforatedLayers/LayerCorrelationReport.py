"""Analyze the paired first-hit runs and write a self-contained comparison."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

from SubpixelReference import _mesh
from ValidateLayerCorrelation import OUT, FIXED_ELL, FIXED_GAP, MODELS, PARTS, PROBES, VIEWS, box_sdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"TungstenGPIS"))
from DenoiseReport import png


def measurements(folder, model, case, probe):
    name, sigma, ell, gap = case
    path = folder / f"{model}-{name}.npz"
    with np.load(path) as raw:
        cfg = json.loads(str(raw["config"]))
        for k, v in dict(model=model, name=name, probe=probe, sigma=sigma, ell=ell, gap=gap).items():
            if v != cfg[k]:
                raise ValueError(f"Mismatched {k} at {path}")
        n = cfg["samples"]
        maps = np.stack([raw[k] for k in PARTS]).astype(float)/n
        rates = raw["rates"]
        if rates.shape != (n, 3) or maps.shape != (3, cfg["size"], cfg["size"]):
            raise ValueError(f"Invalid arrays at {path}")
        np.testing.assert_allclose(maps.mean(axis=(1, 2)), rates.mean(axis=0))
        if np.any(maps[2] > np.minimum(*maps[:2])) or (model == "lattice" and int(raw["mismatch"])):
            raise ValueError(f"Invalid paired passes at {path}")
        a, b, ab = rates.mean(axis=0)
        q = 1 - ab/a
        influence = ((1-q)*rates[:, 0] - rates[:, 2])/a
        row = dict(front=a, back=b, both=ab, conditional=q, se=influence.std(ddof=1)/np.sqrt(n),
                   samples=n*cfg["size"]**2)
        if probe and model == "lattice":
            row["shuffled"] = 1-raw["shuffled"].mean()/a
    return cfg, row, maps


def summarize(row):
    # All T's are transmissions. Visible rear is an unconditional first-hit probability.
    row.update(front_hit=1-row["front"], rear_hit=row["front"]-row["both"],
               back_alone_hit=1-row["back"], lift=row["both"]-row["front"]*row["back"])
    np.testing.assert_allclose(row["front_hit"]+row["rear_hit"]+row["both"], 1.)
    return row


def edge_statistics(folder):
    truth = json.loads((folder/"reference.json").read_text(encoding="utf-8"))
    stats = {}
    for case in PROBES:
        name, sigma, ell, gap = case
        ref = truth[name]
        if ref["ell"] != ell or ref["gap"] != gap:
            raise ValueError("Recompute the CPU reference")
        row = dict(name=name, ratio=gap/ell, ell=ell, gap=gap, sigma=sigma, gp=summarize(ref))
        for model in MODELS:
            cfg, values, _ = measurements(folder, model, case, True)
            row[model] = summarize(values)
        # A steep entrance followed by the zero-mean side wall. The two
        # disjoint optical depths add, giving the same law as a single plate.
        t = .5*math.exp(-(2/9)/(math.pi*ell))
        macro = row["macrofacet"]
        np.testing.assert_allclose([macro["front"], macro["both"]], [t, t*t],
                                   atol=max(.002, 3/math.sqrt(macro["samples"])))
        row["lattice_error"] = row["lattice"]["conditional"]-ref["conditional"]
        row["macrofacet_error"] = macro["conditional"]-ref["conditional"]
        stats[name] = row
    return stats


def view_statistics(folder):
    views = {}
    images = {}
    colors = np.array([[.29, .71, .86], [1., .58, .16], [.035, .06, .10]])
    for case in VIEWS:
        name, sigma, ell, gap = case
        views[name] = row = dict(sigma=sigma, ell=ell, gap=gap)
        for model in MODELS:
            cfg, _, (a, b, ab) = measurements(folder, model, case, False)
            n = cfg["size"]
            _, _, _, holes, _, front_top, *_ = _mesh()
            # Pixel centers on the front face, as in the scene's 24 mm camera.
            x = (np.arange(n)+.5-n/2)*(100-front_top)*24/1000/n
            rim = np.minimum.reduce([np.abs(box_sdf(x[None, :], -x[:, None], rect))
                                     for rect in holes]) <= .05
            if not rim.any():
                raise ValueError("Empty edge mask")
            f, r, t = (arr[rim].mean() for arr in (a, b, ab))
            row[model] = dict(front=f, back=r, both=t, rear_hit=f-t, conditional=1-t/f,
                              pixels=int(rim.sum()), spp=cfg["samples"],
                              transmitted=int(round(t*rim.sum()*cfg["samples"])))
            # Diagnostic display colors. Radiance, shading and BSDF are never measured here.
            composite = np.stack([1-a, a-ab, ab], axis=-1) @ colors
            rear = np.clip(3*(a-ab), 0, 1)[..., None]*colors[1]
            band = np.where(rim[..., None], [.99, .94, .46], composite*.45)
            for channel, pixels in (("layers", composite), ("rear", rear), ("band", band)):
                key = f"{name}-{model}-{channel}"
                images[key] = png(pixels, folder/(key+".png"))
    return views, images


def report(folder):
    edges = edge_statistics(folder)
    views, images = view_statistics(folder)
    for name, v in views.items():
        if v["lattice"]["spp"] != v["macrofacet"]["spp"]:
            raise ValueError(f"Mixed sample counts in {name}")
    data = dict(edge=edges, views=views, fixed_ell=[c[0] for c in FIXED_ELL],
                fixed_gap=[c[0] for c in FIXED_GAP])
    (folder/"metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    with (folder/"edge.csv").open("w", newline="", encoding="utf-8") as stream:
        keys = ["name", "gap", "ell", "sigma", "ratio", "model", "samples", "front", "back", "both",
                "front_hit", "rear_hit", "back_alone_hit", "conditional", "se", "shuffled", "lift", "discretization"]
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in edges.values():
            for model in ("gp", *MODELS):
                writer.writerow(dict(**{k: row[k] for k in keys[:5]}, model=model,
                                     **{k:v for k,v in row[model].items() if k in keys[6:]}))
    data["images"] = images
    template = Path(__file__).with_name("LayerCorrelationReport.html.in").read_text(encoding="utf-8")
    (folder/"report.html").write_text(template.replace("/*DATA*/", json.dumps(data, allow_nan=False)),
                                      encoding="utf-8")
    for r in edges.values():
        print(r["name"], *(f"{100*r[m]['conditional']:.3f}%" for m in ("gp", *MODELS)),
              f"shuffled {100*r['lattice']['shuffled']:.3f}%")
    print(folder/"report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    report(parser.parse_args().output)
