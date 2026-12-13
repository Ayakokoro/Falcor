"""Compare matching Dragon LOD batches, with and without changing the transport model."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from DenoiseReport import display, png
from MacrofacetLODReport import report
from ValidateMacrofacetLOD import ASSETS, METHODS, MODELS, NAME, OUT, cases


def projected_widths(ref):
    """Reuse first-hit depths only if the matching primary mask is identical."""
    from ResolutionStudy import FOV_X, OUT as resolution_dir, pixel_scale

    folder = resolution_dir / NAME / str(ref.config["width"])
    storage = ASSETS / "storage.json"
    if not all(p.is_file() for p in (folder/"L0.npz", folder/"metrics.json", storage)):
        return {}
    samples = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))["samples"]
    count, leftover = divmod(samples, ref.config["spp"]//len(ref.coverage))
    if leftover or not 0 < count <= len(ref.coverage):
        return {}
    with np.load(folder/"L0.npz") as depth:
        if not np.array_equal(depth["coverage"], ref.coverage[:count].mean(axis=0)):
            return {}
        scale = pixel_scale(depth, FOV_X[NAME])
    assets = json.loads(storage.read_text(encoding="utf-8"))["assets"]
    return {(a["level"], a["method"]): scale*a["objects"][0]["voxel_width"] for a in assets}


def cross_mse(delta, prefix):
    """Unbiased squared error of expected images from independent paired batches.

    Exclude the Gram matrix diagonal, including for correlated test/reference rays.
    Jackknife over batches (not pixels) preserves spatial correlation.
    """
    n = len(delta)
    if n < 3:
        raise ValueError("At least three batches are required.")
    flat = np.asarray(delta, dtype=np.float64).reshape(n, -1)
    gram = (flat @ flat.T) / flat.shape[1]
    np.fill_diagonal(gram, 0.)
    total = gram.sum()
    mse = float(total / (n * (n - 1)))
    loo = (total - 2 * gram.sum(axis=1)) / ((n - 1) * (n - 2))
    se = float(np.sqrt((n - 1) * np.mean((loo - loo.mean())**2)))
    rms = math.sqrt(mse) if mse > 0 or not flat.any() else None
    return {prefix + "_mse": mse, prefix + "_mse_se": se, prefix + "_rmse": rms}


class Capture:
    def __init__(self, path):
        self.key = path.stem
        with np.load(path) as data:
            self.config = cfg = json.loads(str(data["config"]))
            self.ms = float(data["ms"])
            raw = data["batches"].astype(np.float64)
        if (self.key != cfg["model"]+"-"+cfg["tag"] or cfg["scene"] != NAME or
                raw.shape != (cfg["batches"], cfg["height"], cfg["width"], 4) or
                cfg["spp"] % len(raw) or not np.isfinite(raw).all() or not self.ms > 0):
            raise ValueError(f"Invalid capture {path}")
        expected = [cfg["seed"] + i*cfg["spp"]//len(raw) for i in range(len(raw))]
        if cfg["seeds"] != expected:
            raise ValueError(f"Overlapping or non-contiguous sample ranges in {path}")
        self.coverage = raw[..., 3]
        self.mask = self.coverage.mean(axis=0)
        rgb = raw[..., :3]
        self.y = rgb.mean(axis=(1, 2)) @ [.2126, .7152, .0722]
        self.tm = display(rgb.mean(axis=0))
        self.smooth = gaussian_filter(rgb, sigma=(0, 2, 2, 0))
        self.lowpass = display(self.smooth.mean(axis=0))


def compare(test, ref):
    diff = np.abs(test.tm - ref.tm)
    mse = float(np.mean(diff**2))
    dy = test.y - ref.y
    drift = float(dy.mean() / ref.y.mean())
    drift_se = float(np.std(dy - drift*ref.y, ddof=1) / math.sqrt(len(dy)) / ref.y.mean())
    return dict(psnr=-10*math.log10(mse) if mse else None, mae=float(diff.mean()),
                foreground_mae=float(np.average(diff.mean(axis=-1), weights=ref.mask)),
                lowpass_mae=float(np.abs(test.lowpass-ref.lowpass).mean()),
                drift=drift, drift_se=drift_se,
                cov_mae=float(np.abs(test.mask-ref.mask).mean()),
                **cross_mse(test.coverage-ref.coverage, "cov"),
                **cross_mse(test.smooth-ref.smooth, "smooth"))


def write_previews(root, test, own, lattice):
    png(test.tm, root / (test.key+".png"))
    png(np.repeat(test.mask[..., None], 3, axis=2), root / (test.key+"-coverage.png"))
    for suffix, ref in (("own", own), ("lattice", lattice)):
        png(4*np.abs(test.tm-ref.tm), root / (test.key+"-"+suffix+".png"))


def write_csv(path, rows):
    def flatten(row):
        flat = {}
        for name, value in row.items():
            if isinstance(value, dict):
                flat.update({name+"_"+k: v for k, v in value.items()})
            else:
                flat[name] = value
        return flat

    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(flatten(rows[0])))
        writer.writeheader()
        writer.writerows(map(flatten, rows))


def analyze(root, models, methods):
    refs, rows, noise = {}, [], {}
    # Select partially covered pixels independently from both sides of each comparison.
    masks = {}
    for model in models:
        mask = Capture(root/"raw"/f"{model}-L0-noise.npz").mask
        masks[model] = (mask >= .05) & (mask <= .95)
        if not masks[model].any():
            raise ValueError(f"No partially covered pixels in {model}")
    for tag, _ in cases(methods):
        captures = {m: Capture(root/"raw"/f"{m}-{tag}.npz") for m in models}
        if tag == "L0":
            refs = captures
            cfg = refs["lattice"].config
            widths = projected_widths(refs["lattice"])
        if "conductor" in models:
            np.testing.assert_array_equal(captures["ggx"].coverage, captures["conductor"].coverage)
        for model, test in captures.items():
            own = refs[model]
            common = ("width", "height", "spp", "batches", "max_bounces", "rr_start", "octree_sigma")
            if any(test.config[k] != cfg[k] for k in common):
                raise ValueError(f"Inconsistent capture settings for {test.key}")
            asset = own if tag == "L0-noise" else captures["lattice"]
            if any(test.config[k] != asset.config[k] for k in ("size", "mtime")):
                raise ValueError(f"Different grid versions at {test.key}")
            if tag == "L0-noise":
                if abs(test.config["seed"]-cfg["seed"]) < cfg["spp"]:
                    raise ValueError(f"Noise control overlaps L0 samples at {test.key}")
                noise[model] = compare(test, own)
                continue
            if test.config["seeds"] != cfg["seeds"]:
                raise ValueError(f"Unpaired seeds at {test.key}")
            level, _, method = tag.partition("-")
            scores = compare(test, own)
            shared = scores if model == "lattice" else compare(test, refs["lattice"])
            for other, metric in ((model, scores), ("lattice", shared)):
                delta = test.coverage - refs[other].coverage
                metric.update(cross_mse(delta[:, masks[other]], "partial_cov"))
            # Remove the L0 transport discrepancy before comparing responses to coarsening.
            response = cross_mse((test.coverage-own.coverage) -
                                 (captures["lattice"].coverage-refs["lattice"].coverage), "cov")
            same_level = cross_mse(test.coverage-captures["lattice"].coverage, "cov")
            lod = int(level[1:]), method or "source"
            rows.append(dict(model=model, level=lod[0], method=lod[1], voxel_px=widths.get(lod),
                             key=test.key, ms=test.ms, coverage=float(test.mask.mean()),
                             mean_y=float(test.y.mean()), own=scores, lattice=shared,
                             response=response, same_level=same_level))
            write_previews(root, test, own, refs["lattice"])
    summary = {k: cfg[k] for k in ("scene", "width", "height", "spp", "batches", "octree_sigma",
                                    "max_bounces", "rr_start", "lattice_mode", "spacing_in_ell")}
    summary.update(models=models, methods=methods, rows=rows, noise=noise, noise_spp=cfg["spp"],
                   partial_pixels={m: int(mask.sum()) for m, mask in masks.items()})
    (root/"metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(root/"metrics.csv", rows)
    write_csv(root/"noise.csv", [dict(model=m, **scores) for m, scores in noise.items()])
    report(root)
    print(f"Wrote {len(rows)} comparisons and {len(noise)} noise controls to {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--skip-conductor", action="store_true")
    args = parser.parse_args()
    analyze(args.output, ("ggx", "lattice") if args.skip_conductor else MODELS, args.methods)
