"""Build the cross-LOD joint-visibility report from the paired Falcor captures."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from BakeLayerLOD import BASE, LEVELS, METHODS, OUT, PROBES, VIEWS, cases
from ValidateLayerCorrelation import FIXED_ELL, FIXED_GAP, H, MODELS, SEED, box_sdf
from SubpixelReference import _mesh
from DenoiseReport import png


def read(path, case, model, level, method, size):
    name, sigma, ell, gap = case
    with np.load(path) as data:
        cfg = json.loads(str(data["config"]))
        for key, val in dict(name=name, model=model, sigma=sigma, ell=ell, gap=gap,
                             seed=SEED, level=level, method=method, size=size).items():
            if cfg[key] != val:
                raise ValueError(f"Mismatch in {key} at {path}")
        counts = data["counts"]
        if counts.shape != (8, size, size, 3) or not np.all(counts.sum(axis=-1)*8 == cfg["spp"]):
            raise ValueError(f"Invalid sample counts at {path}")
        extra = {k: int(data[k]) for k in data.files if k not in ("config", "counts")}
    return cfg, counts, extra


def selection(size, probe, matched):
    if probe:
        return np.ones((size, size), dtype=bool)
    _, _, _, holes, _, z, *_ = _mesh()
    x = (np.arange(size)+.5-size/2)*(100-z)*24/1000/size
    if matched:
        # At the coarsest native image sizes some pixels span both sides of
        # the aperture. Keep a fixed interior area, avoiding the outer edges.
        return np.maximum(np.abs(x[:, None]), np.abs(x[None, :])) <= .85
    mask = np.minimum.reduce([np.abs(box_sdf(x[None, :], -x[:, None], rect)) for rect in holes]) <= .05
    if mask.sum() != 4560:
        raise ValueError("Inconsistent camera or aperture boundaries")
    return mask


def statistics(counts, roi):
    selected = counts[:, roi]
    groups = selected.sum(axis=1, dtype=np.int64)
    f, r, t = map(int, groups.sum(axis=0))
    n = f+r+t
    q = r/(r+t) if r+t else None
    se = None
    if q is not None:
        passed = groups[:, 1]+groups[:, 2]
        influence = (groups[:, 1]-q*passed)/passed.mean()
        se = float(influence.std(ddof=1)/math.sqrt(len(influence)))
    return dict(q=q, q_se=se, pass_count=r+t, samples=n, front_hit=f/n, rear_hit=r/n,
                through=t/n, pass_rate=(r+t)/n, pixels=int(roi.sum()))


def compare(row, base):
    row["q_delta"] = row["q"]-base["q"] if row["q"] is not None and base["q"] is not None else None
    row["through_delta"] = row["through"]-base["through"]
    row["tv"] = .5*sum(abs(row[k]-base[k]) for k in ("front_hit", "rear_hit", "through"))


def image_scores(counts, baseline, roi, spp):
    # Cross-products between distinct, paired seed batches remove the diagonal
    # sampling variance. Keep negative estimates in the machine-readable output.
    b = len(counts)
    d = (counts[:, roi].astype(np.float64)-baseline[:, roi])*(b/spp)
    tv = .5*np.abs(d.mean(axis=0)).sum(axis=-1).mean()
    mse = np.mean(d.sum(axis=0)**2-(d*d).sum(axis=0))/(b*(b-1))
    return dict(pixel_tv=float(tv), pixel_mse=float(mse),
                pixel_rmse=math.sqrt(mse) if mse > 0 or not d.any() else None)


def previews(images, row, counts):
    colors = np.array([[.29, .71, .86], [1., .58, .16], [.035, .06, .10]])
    p = counts.sum(axis=0)/row["spp"]
    for key, pixels in (("layers", p @ colors), ("rear", np.clip(3*p[..., 1:2], 0, 1)*colors[1])):
        stem = row["key"]+"-"+key
        images[stem] = png(pixels, OUT/"previews"/(stem+".png"))


def group(case, model, reference, images, matched_level=None):
    name, sigma, ell, gap = case
    probe = case in PROBES
    size = 128 if probe else 192 >> (matched_level or 0)
    folder = OUT/name
    roi = selection(size, probe, matched_level is not None)
    if probe:
        profiles = json.loads((folder/"profiles.json").read_text(encoding="utf-8"))
        ref = reference[name]
        if ref["ell"] != ell or ref["gap"] != gap:
            raise ValueError(f"Stale CPU reference at {name}")
    for level, method, tag in cases():
        if matched_level and level not in (0, matched_level):
            continue
        key = f"{model}-{tag}"
        path = (folder/str(size) if matched_level else folder)/(key+".npz")
        cfg, counts, extra = read(path, case, model, level, method, size)
        if cfg["mtime"] != (folder/(tag+".gpis")).stat().st_mtime_ns:
            raise ValueError(f"Grid changed since rendering {path}")
        row = statistics(counts, roi)
        row.update(key=f"{name}-{size}-{key}", name=name, model=model, level=level, method=method,
                   step=H*(1 << level), gap=gap, sigma=sigma, ell=ell, width=size, spp=cfg["spp"],
                   ambiguous_full_frame=extra["ambiguous"])
        if level == 0:
            base, baseline = row.copy(), counts
        if row["spp"] != base["spp"]:
            raise ValueError(f"Inconsistent spp at {path}")
        compare(row, base)
        if probe:
            row.update(ref_q=ref["conditional"], ref_through=ref["both"], ref_se=ref["se"], **profiles[tag])
            # The event of staying positive over the whole ray is a subset
            # of being positive at any one point. No correlation model needed.
            z_min = min(row["front_min"], row["back_min"])
            row["gp_upper"] = .5*math.erfc(-z_min/math.sqrt(2.))
            if model == "lattice":
                row["back_only_hit"] = 1-extra["back_pass"]/row["samples"]
                row["shuffled_q"] = extra["shuffled"]/row["pass_count"] if row["pass_count"] else None
                row["mismatch"] = extra["mismatch"]
                row["joint_excess"] = row["through"] - row["pass_rate"]*(1-row["back_only_hit"])
        else:
            row.update(image_scores(counts, baseline, roi, cfg["spp"]))
            row["voxel_px"] = row["step"]*size*1000/(24*(100-.35))
            if matched_level:
                if level == 0:
                    continue
                row.update(q0=base["q"], through0=base["through"])
            elif images is not None:
                previews(images, row, counts)
        yield row


def report():
    reference = json.loads((BASE/"reference.json").read_text(encoding="utf-8"))
    images, rows, matched = {}, [], []
    (OUT/"previews").mkdir(exist_ok=True)
    for model in MODELS:
        for case in (*PROBES, *VIEWS):
            rows.extend(group(case, model, reference, images))
            if case in VIEWS:
                for level in LEVELS:
                    matched.extend(group(case, model, reference, None, level))
    for name, entries in (("metrics", rows), ("matched", matched)):
        keys = list(dict.fromkeys(k for r in entries for k in r))
        with (OUT/(name+".csv")).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=keys)
            writer.writeheader()
            writer.writerows(entries)
    data = dict(methods=METHODS, models=MODELS, fixed_ell=[c[0] for c in FIXED_ELL],
                fixed_gap=[c[0] for c in FIXED_GAP], views=[c[0] for c in VIEWS], rows=rows, matched=matched)
    (OUT/"metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    template = Path(__file__).with_name("LayerLODReport.html.in").read_text(encoding="utf-8")
    data["images"] = images
    (OUT/"report.html").write_text(template.replace("/*DATA*/", json.dumps(data, allow_nan=False)), encoding="utf-8")
    print(f"{len(rows)} main and {len(matched)} matched comparisons, {len(images)} previews")
    print("Back-control mismatches", sum(r.get("mismatch", 0) for r in rows))
    print(OUT/"report.html")


if __name__ == "__main__":
    report()
