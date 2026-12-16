"""Analyze BenchmarkCloudSpacing.py captures without importing Falcor.

    python -B Scene/MountainCloud/AnalyzeSunriseSpacing.py

All differences are relative to q=0.25 at the same ell. Resampling changes
the realization. Estimate uncertainties across paired frames, not pixels.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[2] / "build/sunrise/spacing"


def paired(a, b, scale=100.):
    d = (a - b) * scale
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return float(d.mean()), float(t.ppf(.975, len(d)-1) * se)


def tile_error(a, b, counts, scale):
    # Weighted squared error of tile expectations. Subtract the Monte Carlo
    # variance of the difference of the two sample means before aggregation.
    d = (a-b) * scale
    squared = d.mean(0)**2 - d.var(0, ddof=1)/len(d)
    return float(np.average(squared, weights=counts))


def compare(a, ref):
    p, p0 = a["primary"], ref["primary"]
    y, y0 = a["brightness"], ref["brightness"]
    hit, hit0 = 1.-p[:, 0], 1.-p0[:, 0]
    ratio = y.mean()/y0.mean()
    # First-order CI for the ratio, accounting for the sampled denominator.
    _, y_ci = paired(y, ratio*y0, 100./y0.mean())
    d, d0 = p[:, 2].mean()/hit.mean(), p0[:, 2].mean()/hit0.mean()
    _, depth_ci = paired((p[:, 2]-d*hit)/hit.mean(), (p0[:, 2]-d0*hit0)/hit0.mean(), 1.)
    T, T_ci = paired(p[:, 0], p0[:, 0])
    edge, edge_ci = paired(p[:, 1], p0[:, 1])
    cdf = (p[:, 4:]-p0[:, 4:])*100.
    k = cdf.shape[1]
    cdf_ci = t.ppf(1.-.025/k, len(p)-1)*cdf.std(axis=0, ddof=1)/np.sqrt(len(p))
    counts = a["counts"]
    assert np.array_equal(counts, ref["counts"])
    return dict(T=float(p[:, 0].mean()), T_pp=T, T_ci95_pp=T_ci,
                thinT=float(p[:, 1].mean()), thin_pp=edge, thin_ci95_pp=edge_ci,
                hitDepth=float(d), depthDelta=float(d-d0), depth_ci95=float(depth_ci),
                normalY2=float(p[:, 3].mean()/hit.mean()),
                cdfMax_pp=float(np.max(np.abs(cdf.mean(0)))),
                cdfUpper95_pp=float(np.max(np.abs(cdf.mean(0))+cdf_ci)),
                meanY=float(y.mean()), Y_pct=float(100.*(ratio-1.)), Y_ci95_pct=y_ci,
                tileY_mse_pct2=tile_error(a["tileY"], ref["tileY"], counts, 100./y0.mean()),
                tileT_mse_pp2=tile_error(a["tileT"], ref["tileT"], counts, 100.))


def summarize(folder, timing_folder):
    timing = json.loads((timing_folder / "timing.json").read_text(encoding="utf8"))
    counters = json.loads((folder / "counters.json").read_text(encoding="utf8"))
    with np.load(folder / "pilot.npz") as data:
        roi = data["roi"]
        thin = data["thin"]
        partial = (data["hitRate"] > .05) & (data["hitRate"] < .95)
        thresholds = data["thresholds"].tolist()
    with np.load(folder / "q0.25.npz") as data:
        ref = dict(data)
    assert ref["q"] == .25 and ref["counts"].sum() == roi.sum()
    base, = [i for i in timing["rows"] if i["baseline"]]
    assert len(counters) == len(timing["rows"])
    rows = []
    for case, counts in zip(timing["rows"], counters):
        with np.load(folder / f"q{case['q']:.6g}.npz") as data:
            sample = dict(data)
        assert sample["q"] == case["q"] == counts["q"]
        assert np.allclose(sample["transmission"][roi].mean(), sample["primary"][:, 0].mean())
        assert np.allclose(sample["tileY"] @ sample["counts"] / roi.sum(), sample["brightness"])
        assert np.isfinite(sample["rgb"]).all()
        # The partially transparent cloud is a small fraction of the cloud footprint.
        # Measure it separately so the opaque interior cannot dilute boundary errors.
        partial_diff = (sample["transmission"] - ref["transmission"])[partial]
        row = dict(ell=timing["ell"], q=case["q"], setting=case["setting"], delta=case["delta"],
                   partialT=float(sample["transmission"][partial].mean()), partial_pp=float(100.*partial_diff.mean()),
                   baseline=case["baseline"], primary_ms=case["primary"]["ms"], full_ms=case["full"]["ms"],
                   full_p10=case["full"]["p10"], full_p90=case["full"]["p90"],
                   speedup=base["full"]["ms"]/case["full"]["ms"],
                   visits=counts["full"]["visits"], profiles=counts["full"]["profiles"],
                   **compare(sample, ref))
        rows.append(row)
        print(" ".join(f"{row[k]:.4f}" for k in ("ell", "q", "setting", "full_ms", "speedup", "T_pp",
                      "T_ci95_pp", "thin_pp", "cdfMax_pp", "depthDelta", "Y_pct", "Y_ci95_pct", "tileY_mse_pct2")))
    return dict(width=roi.shape[1], height=roi.shape[0], roi=int(roi.sum()), thin=int(thin.sum()), partial=int(partial.sum()),
                timingWidth=timing["width"], depthThresholds=thresholds, primarySPP=len(ref["primary"]),
                fullSPP=len(ref["brightness"]), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--timings", type=Path, help="Use another sweep's timing data for a different quality resolution")
    args = parser.parse_args()
    print("ell q setting ms speedup T_pp T_ci95_pp thin_pp cdfMax_pp depthDelta Y_pct Y_ci95_pct tileY_mse_pct2")
    summary = [summarize(args.folder / name, (args.timings or args.folder) / name) for name in ("ell0.0065", "ell0.052")]
    (args.folder / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    with (args.folder / "metrics.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]["rows"][0]))
        writer.writeheader()
        for group in summary:
            writer.writerows(group["rows"])
