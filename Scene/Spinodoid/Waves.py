"""Independent ensemble reference, local Rice control and training directions."""

import json
import numpy as np
from scipy.linalg import eigh, toeplitz
from scipy.special import ndtri, j0
import torch

from Design import OUT, POWER, DENSITY, CYCLES, CONES, ANGLES, THICK, precision, coefficients
from Measure import direction, lines, write

M = 512  # z steps, independent of the ray angle
TEST = 2097152
TRAIN = 65536
PHASE = 524288
U = ndtri(1.0 - DENSITY)
DEPTH = np.arange(M + 1) / M


def cap(s, d, cones, cycles):
    """Projected covariance of one random-wave band, averaged on the sphere."""
    phase = 2 * np.pi * cycles * np.asarray(s)
    if max(cones) == 90.0:
        return np.sinc(phase / np.pi)
    c = np.cos(np.radians(cones))
    x, w = np.polynomial.legendre.leggauss(48)
    out = 0.0
    for ci, di in zip(c, d):
        if ci >= 1.0:
            continue
        u = ci + (1.0 - ci) * (x + 1.0) / 2.0
        a = np.outer(phase, u * di)
        b = np.outer(phase, np.sqrt(np.maximum(0.0, (1.0 - u * u) * (1.0 - di * di))))
        out = out + ((np.cos(a) * j0(b)) @ w) * (0.5 * (1.0 - ci))
    return out / (1.0 - c).sum()


def covariance(d, kind, s):
    rate = precision() @ (d * d)
    q = POWER * rate[0] + (1.0 - POWER) * rate[1]
    if kind == "wave":
        a, b = (cap(s, d, cones, cycles) for cones, cycles in zip(CONES, CYCLES))
    elif kind == "dual":
        a, b = np.exp(-0.5 * np.outer(rate, s * s))
    elif kind == "single":
        return np.exp(-0.5 * q * s * s)
    else:
        raise ValueError(kind)
    return POWER * a + (1.0 - POWER) * b


def rice(d, s):
    q = precision() @ (d * d)
    slope = np.sqrt(POWER * q[0] + (1.0 - POWER) * q[1])
    return (1.0 - DENSITY) * np.exp(-np.exp(-0.5 * U * U) * slope * s / (2.0 * np.pi * (1.0 - DENSITY)))


def basis(d, kind, s):
    if kind == "phase":
        # Actual 510 waves in each of the two fixed random direction sets.
        # Draw new uniform phases for each ray; no Gaussian approximation.
        w = coefficients()
        scale = np.repeat(np.sqrt(2.0 * np.array([POWER, 1 - POWER]) / w.shape[1]), w.shape[1])
        a = np.outer(w[:, :, :3].reshape(-1, 3) @ d, s)
        b = np.concatenate([np.cos(a) * scale[:, None], -np.sin(a) * scale[:, None]])
    else:
        c = covariance(d, kind, s)
        eig, vec = eigh(toeplitz(c), driver="evd")
        assert eig.min() > -1.0e-9 and np.isclose(c[0], 1.0)
        keep = eig > 1.0e-10
        b = np.sqrt(eig[keep, None]) * vec[:, keep].T
        assert np.max(abs(np.sum(b * b, axis=0) - 1.0)) < 1.0e-8
    return torch.as_tensor(np.ascontiguousarray(b), dtype=torch.float32, device="cuda")


def survival(d, kind, count, seed):
    s = DEPTH / -d[2]
    mat = basis(d, kind, s)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hit = []

    def stop(a):
        # The first failed sample, with a sentinel for no solid at any step.
        v = (a <= -U).to(torch.uint8)
        z = torch.argmax(v.int(), 1)
        return torch.where((z > 0) | (v[:, 0] > 0), z, v.shape[1])

    for i in range(0, count, 4096):
        q = min(count - i, 4096)
        if kind == "phase":
            p = 2.0 * np.pi * torch.rand((q, len(mat) // 2), generator=gen, device="cuda")
            z = torch.cat([torch.cos(p), torch.sin(p)], 1)
        else:
            z = torch.randn((q, len(mat)), generator=gen, device="cuda")
        y = z @ mat
        hit.append(torch.stack([stop(y), stop(y[:, ::2])], 1))
    a, b = torch.cat(hit, 0).cpu().numpy().T
    fine = 1.0 - np.cumsum(np.bincount(a, minlength=M + 2))[:-1] / count
    coarse = 1.0 - np.cumsum(np.bincount(b, minlength=M // 2 + 2))[:-1] / count
    checks = np.array(THICK) * M // 8
    err = coarse[checks // 2] - fine[checks]
    assert np.all(err >= 0)
    return fine, float(np.max(err))


def main():
    torch.set_float32_matmul_precision("highest")
    details = dict(test_paths=TEST, training_paths=TRAIN, phase_paths=PHASE, steps=M)
    curves = {}
    rows = []
    max_step = 0.0
    for i, a in enumerate(ANGLES):
        d = direction(a)
        s = DEPTH / -d[2]
        q = precision() @ (d * d)
        for kind in ("wave", "single", "dual"):
            c = covariance(d, kind, np.array([0.0, 1.0e-5]))
            assert abs(2.0 * (1.0 - c[1]) / 1.0e-10 - (POWER * q[0] + (1.0 - POWER) * q[1])) < 0.001
            curves[f"cov_{kind}_{a}"] = covariance(d, kind, s)
        values = {"macro": rice(d, s)}
        for k, kind in enumerate(("wave", "phase", "single", "dual")):
            values[kind], drift = survival(d, kind, PHASE if kind == "phase" else TEST, 81271 + 10 * i + k)
            max_step = max(drift, max_step)
            details[f"{kind}_{a}_step_change"] = drift
        for k, x in values.items():
            curves[f"{k}_{a}"] = x
        for t in THICK:
            data = {k: v[t * M // 8] for k, v in values.items()}
            rows.append(dict(angle=a, eighth=t, **data))
            print("angle", a, "eighth", t, "T", *[round(x, 5) for x in data.values()])
    write(rows, OUT / "ensemble.csv")
    np.savez_compressed(OUT / "curves.npz", **curves)
    details["max_drift"] = max_step
    print("max step change", max_step)
    data = []
    train_angles = [(a, b) for a in (1.0, 4.0, 7.0, 13.0, 17.0, 24.0, 29.0, 38.0) for b in (0.0, 90.0, 150.0)]
    # Exclude the four test thicknesses and use dense training along Z.
    idx = np.r_[np.arange(1, 32, 2), np.arange(34, M, 6)]
    idx = idx[~np.isin(idx, np.asarray(THICK) * M // 8)]
    for j, (a, b) in enumerate(train_angles):
        d = direction(a, b)
        T, drift = survival(d, "wave", TRAIN, 34721 + j)
        o, v, L = lines(np.full((len(idx), 2), 0.5), DEPTH[idx], a, b)
        data.append(np.column_stack((o, v, L, T[idx])))
    np.save(OUT / "stationary.npy", np.concatenate(data).astype("f"))
    details.update(training_angles=train_angles, depth_samples=len(idx))
    (OUT / "ensemble.json").write_text(json.dumps(details, indent=2) + "\n")
    print("training groups", len(data), "depths", len(idx))


if __name__ == "__main__":
    main()
