"""Fit a homogeneous GPIS survival LUT for the Sunrise cloud.

From the repository root, run python -B Scene/MountainCloud/FitStationaryCloud.py.
Requires NumPy and SciPy. No Falcor device, assets or renderer are needed.
The generated C++ array stores fitted normalized means, indexed by the Rice
mean for the same target alpha = extinction times correlation length.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[2]
HEADER = ROOT / "Source/RenderPasses/LatticeGPIS/StationaryCloudLUT.inl"
OUTPUT = ROOT / "build/sunrise/stationary-lut"
STEP = 1. / 16
U = np.arange(-2., 3. + STEP, STEP)
TAU = np.linspace(0., 4., 401)
DX = 1. / 16  # Sampling stride of the offline reference in units of ell.


def rate(u):
    """Mean downcrossings per unit positive length, with ell = 1."""
    return np.exp(-.5 * u**2) / (2 * np.pi * ndtr(u))


def paths(seed, batches):
    # Periodic white-noise convolution. The autocorrelation of exp(-x^2)
    # is proportional to exp(-x^2/2). Truncate its tails at four lengths.
    rng = np.random.default_rng(seed)
    radius = round(4 / DX)
    weights = np.exp(-(DX * np.arange(-radius, radius + 1))**2)
    weights /= np.linalg.norm(weights)
    for _ in range(batches):
        z = rng.normal(size=2**20)
        yield np.convolve(np.pad(z, radius, mode="wrap"), weights, mode="valid").astype(np.float32)


def positive_runs(field, u):
    positive = field > np.float32(-u)
    edges = np.flatnonzero(positive[1:] != positive[:-1])
    if positive[-1] != positive[0]:
        edges = np.append(edges, len(field) - 1)
    if not len(edges):
        raise RuntimeError("The trajectory is too short to resolve a complete crossing.")
    # Alternating runs, with the last end wrapping to the first edge.
    lengths = np.roll(edges, -1) - edges
    lengths[-1] += len(field)
    return lengths[int(positive[0])::2]


def prefix_counts(runs):
    # Every integer interval of length L contributes max(L-k,0) starting
    # positions that survive lag k. Include the final zero for interpolation.
    counts = np.bincount(runs)
    return np.r_[counts[::-1].cumsum().cumsum()[::-1][1:], 0]


def train(batches):
    # Tabulate one survival curve per threshold. The known mean positive
    # run length 1/rate(u) supplies a scale control variate for training.
    # Independent validation below uses raw lengths, without this adjustment.
    tau = np.linspace(0., 8., 1601)
    curves = np.zeros((len(U), len(tau)))
    totals = np.zeros(len(U))
    for x in paths(844017, batches):
        for j, u in enumerate(U):
            runs = positive_runs(x, u)
            counts = prefix_counts(runs)
            curves[j] += np.interp(tau * runs.mean(), np.arange(len(counts)), counts)
            totals[j] += counts[0]
    curves /= totals[:, None]

    # At target rate a and candidate mean v use lag tau/a, which spans
    # tau*rate(v)/a average positive run lengths of the candidate.
    weights = np.ones_like(TAU)
    weights[[0, -1]] = .5
    goal = np.exp(-TAU)
    raw = []
    for u in U:
        def loss(v):
            j = min(len(U) - 2, int((v - U[0]) / STEP))
            f = (v - U[j]) / STEP
            mix = (1. - f) * curves[j] + f * curves[j + 1]
            model = np.interp(TAU * (rate(v) / rate(u)), tau, mix)
            return weights @ (model - goal)**2

        # With this kernel positive runs are more regular than exponential
        # at moderate u. Permit only the compensating upward shift.
        if u == U[-1]:
            raw.append(u)
        else:
            result = minimize_scalar(loss, bounds=(u, U[-1]), method="bounded")
            if not result.success:
                raise RuntimeError(result.message)
            raw.append(result.x if result.fun < loss(u) else u)

    # Smooth small Monte Carlo fluctuations, extrapolating the lower-end
    # slope before filtering. Blend back to Rice in the dilute limit.
    offsets = np.asarray(raw) - U
    pad = offsets[0] + (offsets[0] - offsets[4]) * np.arange(8, 0, -1) / 4.
    offsets = gaussian_filter1d(np.r_[pad, offsets], 1.6)[len(pad):]
    f = np.clip((3. - U) / .75, 0., 1.)
    table = (U + f**2 * (3 - 2*f) * offsets).astype(np.float32)
    if not (np.all(np.diff(table) > 0) and table[-1] == U[-1] and np.all(table >= U)):
        raise RuntimeError("Invalid stationary cloud mean table")
    return table, raw


def validate(table, batches):
    # Six off-knot density/length combinations from the Sunrise experiments.
    examples = [(rho, ell) for rho in (.1, .5, 1.) for ell in (.052, .0065)]
    extra = [brentq(lambda u: rate(u) - 13*rho*ell, U[0], U[-1]) for rho, ell in examples]
    base = np.r_[U, extra]
    fitted = np.interp(base, U, table)
    lags = TAU[None, :] / (rate(base)[:, None] * DX)
    stats = np.zeros((2, len(base), len(TAU)))
    for x in paths(231307, batches):
        for j, (a, b) in enumerate(zip(base, fitted)):
            for m, u in enumerate((a, b)):
                counts = prefix_counts(positive_runs(x, u))
                stats[m, j] += np.interp(lags[j], np.arange(len(counts)), counts)
    curves = stats / stats[:, :, :1]
    diff = curves - np.exp(-TAU)
    error = np.sqrt(np.mean(diff**2, axis=-1))
    metrics = []
    for j, u in enumerate(base):
        entry = dict(alpha=rate(u), rice=u, fitted=fitted[j], riceRmse=error[0, j],
                     fittedRmse=error[1, j], riceAtOne=curves[0, j, 100], fittedAtOne=curves[1, j, 100])
        if j >= len(U):
            rho, ell = examples[j-len(U)]
            entry.update(rho=rho, ell=ell)
            print(f"rho {rho} ell {ell} mean {u:.5f} -> {fitted[j]:.5f} "
                  f"RMSE {error[0,j]:.5%} -> {error[1,j]:.5%}")
        metrics.append(entry)
    return metrics, curves


def header(table):
    lines = ["// Generated by Scene/MountainCloud/FitStationaryCloud.py.",
             "// Fitted u = mu/sigma for equally spaced Rice means from -2 to 3.",
             f"constexpr float kCloudLutMinU = {U[0]:.1f}f;",
             f"constexpr float kCloudLutStep = {STEP}f;",
             "constexpr float kCloudLutValues[] = {"]
    for i in range(0, len(table), 6):
        lines.append("    " + " ".join(f"{v:.9f}f," for v in table[i:i+6]))
    return "\n".join(lines + ["};", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, default=HEADER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--training", type=int, default=64)
    parser.add_argument("--validation", type=int, default=48)
    args = parser.parse_args()
    if min(args.training, args.validation) < 1:
        parser.error("Use at least one independent batch per split.")
    args.output.mkdir(exist_ok=True, parents=True)
    lut, original = train(args.training)
    args.header.write_text(header(lut), encoding="utf8")
    print(f"Wrote {len(lut)} means to {args.header}", flush=True)
    metrics, curves = validate(lut, args.validation)
    report = dict(trainingBatches=args.training, validationBatches=args.validation, samplesPerBatch=2**20,
                  spacingInEll=DX, opticalDepthMax=TAU[-1], rawFitted=original,
                  nodes=metrics[:len(U)], examples=metrics[len(U):])
    (args.output / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    np.savez(args.output / "validation.npz", tau=TAU, rice=curves[0], fitted=curves[1])
