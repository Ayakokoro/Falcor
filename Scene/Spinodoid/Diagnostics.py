"""Identify the thickness dependence a single homogeneous rate cannot match."""

import json
import numpy as np
import torch

from Design import OUT, DENSITY, SIDE, N
from Measure import direction, write
from Benchmark import field
from Waves import U, basis


def memory(p, a, b):
    # At a random section, both adjacent segments being clear implies the
    # shared endpoint is air. Conditional independence would give b = a^2/p.
    gap = b - a * a / p
    corr = (p * b - a * a) / (a * (p - a))
    # Closest homogeneous exponential on these two lengths in L-infinity.
    # Set fitted A = x, B = x^2/p, and equate the signed errors a-x, x^2/p-b.
    x = (np.sqrt(p * p + 4.0 * p * (a + b)) - p) / 2.0
    assert np.isclose(x - a, b - x * x / p)
    return dict(
        p=float(p),
        T1=float(a),
        T2=float(b),
        gap_pp=float(100.0 * gap),
        conditional_corr=float(corr),
        min_max_pp=float(100.0 * abs(x - a)),
        best_A=float(x),
        best_B=float(x * x / p),
    )


def check(kind, total):
    # Independent, twice denser check for the two prespecified axial cuts.
    s = np.arange(257) / 1024.0
    mat = basis(direction(0), kind, s)
    rng = torch.Generator(device="cuda").manual_seed(643951)
    output = []
    for i in range(0, total, 4096):
        k = min(4096, total - i)
        if kind == "phase":
            p = torch.rand((k, len(mat) // 2), device="cuda", generator=rng) * 2.0 * np.pi
            z = torch.cat((torch.cos(p), torch.sin(p)), 1)
        else:
            z = torch.randn((k, len(mat)), device="cuda", generator=rng)
        x = z @ mat
        # Use the average of both marginal measurements, exploiting stationarity.
        left = (x[:, :129] > -U).all(1)
        right = (x[:, 128:] > -U).all(1)
        output.append(torch.stack((x[:, 128] > -U, left, right, left & right), 1))
    data = torch.cat(output).cpu().numpy()
    p, left, right, b = data.mean(0)
    result = memory(1.0 - DENSITY, (left + right) / 2.0, b)
    result.update(kind=kind, paths=total, p_observed=float(p), T_left=float(left), T_right=float(right))
    # Independent paths, paired left/right and joint endpoints. Use a paired
    # nonparametric bootstrap via the four possible joint outcome counts.
    count = np.bincount(data[:, 1] * 2 + data[:, 2], minlength=4)
    boot = np.random.default_rng(73218).multinomial(total, count / total, 10000) / total
    a = boot[:, 3] + 0.5 * (boot[:, 1] + boot[:, 2])
    gap = boot[:, 3] - a * a / (1.0 - DENSITY)
    result["gap_band_pp"] = np.percentile(gap * 100.0, [2.5, 97.5]).tolist()
    return result


def geometry():
    rows = []
    for level, method in [("design", "dual"), ("0", "macro"), ("0", "single"), ("0", "dual")]:
        v = field(method, level)[0, 0, 0].astype(float)
        q = (np.cos(v[1]) ** 2 * v[2:5] + np.sin(v[1]) ** 2 * v[5:]) * (N / SIDE) ** 2
        ell = 1.0 / np.sqrt(q)
        rate = np.exp(-0.5 * v[0] ** 2) / (2.0 * np.pi * ell)
        if level == "design":
            ref = rate
        row = dict(level=level, method=method, power_long=np.sin(v[1]) ** 2)
        for k, axis in enumerate("xyz"):
            row.update(
                {
                    f"ell_{axis}_mm": ell[k],
                    f"rate_{axis}_mm_inv": rate[k],
                    f"rate_change_{axis}_pct": 100.0 * (rate[k] / ref[k] - 1.0),
                }
            )
        rows.append(row)
    write(rows, OUT / "geometry.csv")


if __name__ == "__main__":
    geometry()
    result = [check("wave", 2**20), check("phase", 2**19)]
    print(result)
    (OUT / "memory.json").write_text(json.dumps(result, indent=2) + "\n")
