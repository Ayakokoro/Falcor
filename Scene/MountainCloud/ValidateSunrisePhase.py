"""Paired test of the 1D lattice phase on the Sunrise scene, with and without density filtering."""
import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

SCENE = Path(__file__).resolve().parent
BUILD = SCENE.parents[1] / "build"
ASSETS = BUILD / "sunrise"
OUT = ASSETS / "phase"
MODES = {"reference": ["--reference"], "fixed": [], "random": ["--random-phase"]}
ROIS = {
    "frame": (0, 0, 512, 288),
    "bank": (135, 190, 382, 268),
    # Same spot as the original 1024x576 filtering test, at half resolution.
    "stripes": (208, 200, 258, 236),
}
LUMA = np.array([.2126, .7152, .0722])


def bake_unfiltered_cloud(output=OUT):
    # Change only the density prefilter. All modes use the same VDB within a group.
    output.mkdir(parents=True, exist_ok=True)
    layout = json.loads((SCENE / "SunriseClouds.json").read_text(encoding="utf-8"))
    layout["filterSigma"] = 0.
    layout["credit"] = layout["credit"].replace("composited and filtered", "composited")
    (output / "raw.json").write_text(json.dumps(layout, indent=2), encoding="utf-8")
    subprocess.run([BUILD / "windows-vs2022/bin/Release/CloudLayoutBake.exe",
                    ASSETS / "assets/wdas_cloud_quarter.vdb", output / "raw.json", output / "raw.vdb"], check=True)


def render(samples, output=OUT, modes=MODES):
    bake_unfiltered_cloud(output)
    for prefix, cloud in [("", ASSETS / "SunriseClouds.vdb"), ("raw-", output / "raw.vdb")]:
        for mode, flags in modes.items():
            name = prefix + mode
            print(f"Rendering {name} at {samples} spp", flush=True)
            with (output / (name + ".log")).open("w") as log:
                subprocess.run([sys.executable, SCENE / "RenderSunrise.py", "--width", "512", "--height", "288",
                                "--samples", str(samples), "--linear", "--half", "--cloud", cloud, *flags,
                                "--output", output / (name + ".png")], check=True, stdout=log, stderr=subprocess.STDOUT)


def read_halves(name, samples, output=OUT):
    # The renderer prints a checkpoint on both the half and final frames.
    # PowerShell may capture native output in UTF-16, while subprocess uses bytes.
    log = (output / (name + ".log")).read_bytes()
    text = log.decode("utf-16" if log.startswith(b"\xff\xfe") else "utf-8", errors="replace")
    counts = [int(n) for n in re.findall(r"^(\d+) spp,", text, flags=re.MULTILINE)]
    if not counts or counts[-1] != samples or samples // 2 not in counts:
        raise ValueError(f"Sample count mismatch for {name}. Check the log and --samples.")
    full, first = [np.load(output / (name + suffix)).astype(np.float64) for suffix in (".npy", ".half.npy")]
    if full.shape != (288, 512, 3) or first.shape != full.shape or not np.isfinite([full, first]).all():
        raise ValueError(f"Bad linear output for {name}")
    return np.stack([first, 2 * full - first])


def column_steps(rgb):
    # Adjacent column jumps in mean luminance. Persistent vertical edges survive averaging over y.
    return np.diff((rgb @ LUMA).mean(axis=-2), axis=-1)


def compare(images, box):
    x0, y0, x1, y1 = box
    parts = {key: value[:, y0:y1, x0:x1] for key, value in images.items()}
    result = {}
    errors = {}
    for mode, pair in parts.items():
        avg = pair.mean(axis=0)
        steps = column_steps(avg)
        stats = dict(mean_y=float((avg @ LUMA).mean()), column_step_rms=float(np.sqrt(np.mean(steps**2))))
        result[mode] = stats
        if mode == "reference":
            continue
        a, b = pair - parts["reference"]
        # E[(A1-R1)(A2-R2)] cancels the variance term if the two halves are independent.
        # Keep the sign of this finite-sample estimate, including near zero.
        errors[mode] = (a * b).mean(axis=-1)
        stats.update(rgb_rmse=float(np.sqrt(np.mean(((a + b) * .5)**2))),
                     cross_mse=float(errors[mode].mean()),
                     column_step_error_rms=float(np.sqrt(np.mean((steps - column_steps(parts["reference"].mean(0)))**2))))
    delta = errors["random"] - errors["fixed"]
    result["paired"] = dict(delta_cross_mse=float(delta.mean()),
                            pixel_se=float(delta.std(ddof=1) / np.sqrt(delta.size)),
                            half_delta_rgb_mse=[float(np.mean((a-r)**2 - (b-r)**2))
                                               for a, b, r in zip(parts["random"], parts["fixed"], parts["reference"])])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--report-only", action="store_true", help="Read the existing six renders at the specified sample count.")
    args = parser.parse_args()
    if args.samples < 2 or args.samples % 2:
        parser.error("Use an even number of samples.")
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        render(args.samples)
    report = dict(width=512, height=288, samples=args.samples, seed=20261024, boxes_xyxy=ROIS,
                  reference="SunrisePathTracer: original triangles, native VDB, isotropic scattering",
                  notes="Linear RGB. Negative delta favors random phase. Pixel SE is a spatial diagnostic, not a confidence interval across scenes.")
    urls = {}
    for label, prefix in [("filtered", ""), ("unfiltered", "raw-")]:
        images = {mode: read_halves(prefix + mode, args.samples) for mode in MODES}
        for mode in MODES:
            if not np.array_equal(images[mode][:, :60], images["reference"][:, :60]):
                raise RuntimeError(f"Camera, seed or sky mismatch for {prefix + mode}")
            data = (OUT / (prefix + mode + ".png")).read_bytes()
            urls[prefix + mode] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        if np.array_equal(images["fixed"], images["random"]):
            raise RuntimeError("Phase toggle made no change.")
        report[label] = {roi: compare(images, box) for roi, box in ROIS.items()}
        print(label, report[label]["bank"])
    metrics = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "metrics.json").write_text(metrics, encoding="utf-8")
    template = (SCENE / "SunrisePhase.html.in").read_text(encoding="utf-8")
    (OUT / "compare.html").write_text(template.replace("__IMAGES__", json.dumps(urls)).replace("__REPORT__", metrics),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
