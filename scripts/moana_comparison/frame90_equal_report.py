"""Evaluate the completed Frame 90 sweep with the local HDR-FLIP executable.

The primary statistic is mean per-image error across three trials. Regional
statistics pool the corresponding full-frame error maps, never re-exposing a crop.
"""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import flip_evaluator
import numpy as np
import OpenEXR
from PIL import Image

import frame90_equal_regions as regions
from frame90_equal_pbrt import SEEDS, SPPS

ROOT = regions.OUT.parent
RECHECK = "--recheck-gpu" in sys.argv[1:]
FALCOR = ROOT / ("falcor-recheck" if RECHECK else "falcor")
OUT = ROOT / ("report-recheck" if RECHECK else "report")
CLI = os.environ.get("MOANA_FLIP") or shutil.which("flip.exe") or str(
    Path(sys.executable).parent / "Scripts/flip.exe"
)
PPD = 67
LIMITS = (.30, .25, .20, .15, .10)
METHODS = ("pbrt", "falcor")
LUMA = np.array([.2126, .7152, .0722])
MASKS = {"full": np.ones(regions.SHAPE, dtype=bool), **regions.masks()}
FIELDS = ("seconds", "flip", "mae_y", "rmse_y", "bias_y", "bias_pct")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_table(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exr(path, spp):
    image = OpenEXR.File(str(path))
    data = image.channels()["RGB"].pixels
    hdr = image.header()
    if hdr["samplesPerPixel"] != spp or data.shape != (*regions.SHAPE, 3):
        raise ValueError(f"Incorrect EXR size or sample count: {path}")
    return data, float(hdr["renderTimeSeconds"])


def png(path, rgb):
    # Match the native preview at EV 0. Metric inputs remain linear HDR.
    x = np.clip(rgb, 0., 1.)
    x = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    Image.fromarray(np.uint8(np.rint(x*255))).save(path)


def get_frame(method, seed, spp):
    source = (FALCOR if method == "falcor" else ROOT / method) / f"s{seed}" / str(spp)
    target = source.with_suffix(".exr")
    if method == "pbrt":
        rgb, seconds = exr(target, spp)
    else:
        rgb = np.load(source.with_suffix(".npy"), allow_pickle=False)
        timing = read_json(source.with_suffix(".json"))
        if timing["run"] != seed or timing["spp"] != spp:
            raise ValueError(f"Mismatched Falcor measurements: {source}")
        seconds = float(timing["seconds"])
        if rgb.dtype != np.float32 or rgb.shape != (*regions.SHAPE, 3):
            raise ValueError(f"Expected full float32 RGB: {source}")
        np.testing.assert_allclose(rgb.mean((0, 1), dtype=float), timing["mean_rgb"], atol=1e-7)
        metadata = {"samplesPerPixel": spp, "renderTimeSeconds": seconds}
        OpenEXR.File(metadata, {"RGB": np.ascontiguousarray(rgb)}).write(str(target))
        np.testing.assert_array_equal(exr(target, spp)[0], rgb)
    if not np.isfinite(rgb).all() or not np.isfinite(seconds) or seconds <= 0 or np.ptp(rgb) < .01:
        raise ValueError(f"Invalid capture: {source}")
    return target, rgb, seconds


def run_flip(reference, paths, folder):
    folder.mkdir(exist_ok=True, parents=True)
    table = folder / "flip.csv"
    table.write_bytes(b"")
    cmd = [CLI, "-r", str(reference), "-t", *map(str, paths), "-ppd", str(PPD),
           "-tm", "ACES", "-c", table.name, "-nexm", "-nerm"]
    result = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    (folder / "flip.log").write_text(subprocess.list2cmdline(cmd)+"\n"+result.stdout+result.stderr, encoding="utf8")
    result.check_returncode()
    with table.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(paths):
        raise RuntimeError(f"FLIP did not process every frame in {folder}")
    for row, path in zip(rows, paths):
        if not Path(row["Test"]).samefile(path) or not Path(row["Reference"]).samefile(reference):
            raise ValueError("Unexpected CLI input order")
        errors, mean, config = flip_evaluator.evaluate(
            str(reference), str(path), "HDR", applyMagma=False, parameters={"ppd": float(PPD)})
        errors = errors.reshape(regions.SHAPE)
        pooled = float(row["Mean"])
        # flip.exe writes only a six-decimal pooled mean. Reuse the library's
        # floating-point map for crops and check the full image against the CLI.
        np.testing.assert_allclose(mean, pooled, atol=1.e-6, rtol=0.)
        # Summing 691,200 values in float64 differs slightly from FLIP's
        # single-precision reduction. Only use the former for region masks.
        np.testing.assert_allclose(errors.mean(dtype=float), pooled, atol=5.e-4, rtol=0.)
        if not np.isfinite(errors).all() or config["tonemapper"] != "aces":
            raise ValueError(f"Bad FLIP output in {folder}")
        yield pooled, errors, config


def evaluate():
    ref = ROOT / "pbrt/ref.exr"
    rgb, ref_seconds = exr(ref, 4096)
    if not np.isfinite(rgb).all() or np.ptp(rgb) < .01:
        raise ValueError("Invalid reference")
    ref_y = rgb @ LUMA
    png(OUT / "ref.png", rgb)
    trial_rows, averages, settings = [], [], None
    for spp in SPPS:
        for method in METHODS:
            frames = [get_frame(method, seed, spp) for seed in SEEDS]
            png(OUT / f"{method}-{spp}.png", frames[0][1])
            # Write the first trial's heat map separately. CLI -b changes
            # CSV filenames, so the pooled numerical run retains native names.
            basename = f"error-{method}-{spp}"
            subprocess.run([CLI, "-r", ref, "-t", frames[0][0], "-ppd", str(PPD),
                            "-tm", "ACES", "-nexm", "-b", basename, "-d", OUT],
                           check=True, stdout=subprocess.DEVNULL)
            with Image.open(OUT / (basename + ".png")) as image:
                if image.size != regions.SHAPE[::-1]:
                    raise ValueError("Unexpected heat map size")
            errors = run_flip(ref, [x[0] for x in frames], OUT / "cli" / method / str(spp))
            luminance = np.stack([frame @ LUMA for _, frame, _ in frames])
            if any(np.array_equal(a, b) for i, a in enumerate(luminance) for b in luminance[:i]):
                raise ValueError(f"Duplicate trial in {method} at {spp} spp")
            delta = luminance - ref_y
            for idx, (pooled, error, params) in enumerate(errors):
                if settings is None:
                    settings = params
                if settings != params:
                    raise ValueError("FLIP reference exposure range changed")
                for name, mask in MASKS.items():
                    d = delta[idx][mask]
                    trial_rows.append(dict(method=method, spp=spp, region=name, trial=idx+1,
                        run=SEEDS[idx], seconds=frames[idx][2],
                        flip=pooled if name == "full" else float(error[mask].mean(dtype=float)),
                        mae_y=float(np.abs(d).mean()), rmse_y=float(np.sqrt(np.square(d).mean())),
                        bias_y=float(d.mean()), bias_pct=float(100*d.mean()/ref_y[mask].mean())))
            for name, mask in MASKS.items():
                samples = [r for r in trial_rows if r["method"] == method and r["spp"] == spp and r["region"] == name]
                if len(samples) != len(SEEDS):
                    raise RuntimeError("Incomplete FLIP results")
                row = dict(method=method, spp=spp, region=name, pixels=int(mask.sum()))
                for metric in FIELDS:
                    values = [a[metric] for a in samples]
                    row[metric] = float(np.mean(values))
                    row[metric+"_sd"] = float(np.std(values, ddof=1))
                row["noise_y"] = float(np.sqrt(luminance[:, mask].var(axis=0, ddof=1).mean()))
                averages.append(row)
                if name == "full":
                    print(f"{method:6} {spp:3} spp  HDR-FLIP {row['flip']:.5f}  {row['seconds']:.3f}s", flush=True)
    return dict(reference_seconds=ref_seconds, flip_settings=settings, rows=averages), trial_rows


def crossings(rows):
    """First tested level meeting the target there and at every finer sample budget."""
    for name in MASKS:
        for threshold in LIMITS:
            result = dict(region=name, max_flip=threshold)
            for method in METHODS:
                curve = [r for r in rows if r["region"] == name and r["method"] == method]
                if tuple(r["spp"] for r in curve) != SPPS:
                    raise ValueError("Incomplete convergence curve")
                first = next((r for i, r in enumerate(curve)
                              if all(t["flip"] <= threshold for t in curve[i:])), None)
                for metric in ("spp", "flip", "seconds"):
                    result[method + "_" + metric] = first[metric] if first else None
            for metric in ("spp", "seconds"):
                p, f = (result[m + "_" + metric] for m in METHODS)
                result[metric + "_ratio"] = p / f if p and f else None
            yield result


def main():
    if (FALCOR / "status.txt").read_text() != "complete":
        raise RuntimeError("Waiting for the full Falcor sweep")
    pbrt = read_json(ROOT / "pbrt/progress.json")
    if pbrt["state"] != "complete" or pbrt["completed"] != 31:
        raise RuntimeError("Waiting for the PBRT reference and all 30 trial renders")
    if not regions.OUT.joinpath("preview.png").is_file():
        regions.main()
    OUT.mkdir(exist_ok=True)
    report, trials = evaluate()
    pairs = list(crossings(report["rows"]))
    save_table("trials.csv", trials)
    save_table("metrics.csv", report["rows"])
    save_table("crossings.csv", pairs)
    report.update(crossings=pairs, regions=regions.BOXES, falcor=read_json(FALCOR / "settings.json"),
                  gpu_recheck=RECHECK)
    with (ROOT / "load.csv").open(encoding="utf8", newline="") as f:
        report["load"] = list(csv.DictReader(f))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    build_viewer(report)
    for r in pairs:
        if r["region"] == "full":
            print(f"FLIP <= {r['max_flip']:.2f}   PBRT {r['pbrt_spp']}   Falcor {r['falcor_spp']}")
    print(OUT / "index.html")


def build_viewer(report):
    template = Path(__file__).with_name("frame90_equal_view.html").read_text(encoding="utf8")
    data = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    (OUT / "index.html").write_text(template.replace("__REPORT__", data), encoding="utf8")


if __name__ == "__main__":
    main()
