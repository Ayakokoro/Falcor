"""A/B/C/D density reconstruction test and a cubic root control on the Sunrise scene."""
import argparse
import base64
import json

import numpy as np

from ValidateSunrisePhase import ASSETS, LUMA, ROIS, SCENE, column_steps, read_halves, render

OUT = ASSETS / "order"
MODES = {
    "A": ["--reference"],     # Original VDB + triangles
    "B": ["--coarse-pt"],     # Clipmap density + triangles
    "C": ["--band", "0"],     # Interpolate nodal GPIS parameters
    "D": ["--density-first", "--band", "0"],  # Interpolate raw values before conversion
    "E": ["--density-first", "--refine-roots", "--band", "0"],  # Check cubic candidates
}


def highpass(rgb):
    """Subtract the local 9x9 mean luminance. Only count complete windows."""
    y = rgb @ LUMA
    s = np.pad(y.cumsum(-2).cumsum(-1), ((0, 0), (1, 0), (1, 0)))
    box = (s[:, 9:, 9:] - s[:, :-9, 9:] - s[:, 9:, :-9] + s[:, :-9, :-9]) / 81
    return y[:, 4:-4, 4:-4] - box


def analyze(images, box):
    x0, y0, x1, y1 = box
    parts = {k: v[:, y0:y1, x0:x1] for k, v in images.items()}
    detail = {k: highpass(v) for k, v in parts.items()}
    stats = {}
    for mode, pair in parts.items():
        avg = pair.mean(axis=0)
        values = dict(mean_y=float((avg @ LUMA).mean()),
                      column_step_rms=float(np.sqrt(np.mean(column_steps(avg)**2))))
        for ref in ("A", "B", "C", "D"):
            if mode <= ref:
                continue
            a, b = pair - parts[ref]
            err = (a + b) * .5
            steps = column_steps(err)
            ha, hb = detail[mode] - detail[ref]
            # The two independent half-averages give a variance-corrected
            # estimate for each squared difference. A negative estimate can
            # occur near zero, so keep it signed instead of taking its root.
            values["vs_" + ref] = dict(
                rgb_rmse=float(np.sqrt(np.mean(err**2))),
                cross_mse=float(np.mean(a*b)),
                column_error=float(np.sqrt(np.mean(steps**2))),
                column_cross_mse=float(np.mean(column_steps(a)*column_steps(b))),
                highpass_rmse=float(np.sqrt(np.mean(((ha + hb) * .5)**2))),
                highpass_cross_mse=float(np.mean(ha*hb)),
            )
        stats[mode] = values
    for ref in ("A", "B"):
        delta = stats["delta_vs_" + ref] = {}
        for new, old in (("D", "C"), ("E", "C"), ("E", "D")):
            a, b = parts[new] - parts[ref], parts[old] - parts[ref]
            key = new + "_minus_" + old
            delta["half_mse_" + key] = ((a*a - b*b).mean(axis=(1, 2, 3))).tolist()
            delta["half_column_mse_" + key] = ((column_steps(a)**2 - column_steps(b)**2).mean(axis=1)).tolist()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.samples < 2 or args.samples % 2:
        parser.error("Use an even number of samples.")
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        render(args.samples, OUT, MODES)
    report = dict(width=512, height=288, samples=args.samples, seed=20261024, resolution=129, levels=3,
                  boxes_xyxy=ROIS, flags=MODES, fieldBandSigma=0.0, randomLatticePhase=False,
                  note="Linear RGB before tone mapping. All measurements refer to the corresponding input density. "
                       "C/D use the same nodal SDF and density, but the order of the nonlinear cloud/terrain blend also changes. "
                       "E checks D's candidate roots. Highpass is luminance minus its 9x9 local average on complete windows.")
    urls = {}
    for tag, prefix in (("filtered", ""), ("unfiltered", "raw-")):
        images = {mode: read_halves(prefix + mode, args.samples, OUT) for mode in MODES}
        for mode, image in images.items():
            if not np.array_equal(images["A"][:, :60], image[:, :60]):
                raise ValueError("Camera or sky mismatch for " + prefix + mode)
            baseline = {"B": "A", "D": "C", "E": "D"}.get(mode)
            if baseline and np.array_equal(image, images[baseline]):
                raise ValueError("Reconstruction switch had no effect for " + prefix + mode)
            png = (OUT / (prefix + mode + ".png")).read_bytes()
            urls[prefix + mode] = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        report[tag] = {roi: analyze(images, box) for roi, box in ROIS.items()}
        print(tag, "bank, RMSE vs B", *(report[tag]["bank"][mode]["vs_B"]["rgb_rmse"] for mode in ("C", "D", "E")))
    metrics = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "metrics.json").write_text(metrics, encoding="utf-8")
    html = (SCENE / "SunriseOrder.html.in").read_text(encoding="utf-8")
    (OUT / "compare.html").write_text(html.replace("__IMAGES__", json.dumps(urls)).replace("__REPORT__", metrics),
                                      encoding="utf-8")


if __name__ == "__main__":
    main()
