"""Two independent random-wave bands for a 25.4 mm columnar spinodoid.

XYZ in the centered unit cube in the renderer, ZYX arrays in Python. The
longitudinal axis is Z. A negative field denotes solid. Grids sample centers.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build/Spinodoid"
DIR = HERE / "Models"
SIDE = 25.4
N = 500
SEED = 12361
BANDS = ("column", "fine")
CONES = ((20.0, 15.0, 0.0), (90.0, 0.0, 0.0))
WAVES = 510
CYCLES = (5.0, 15.0)
DENSITY = 0.40
POWER = 0.90
BEAD = 0.40
THICK = (1, 2, 4, 8)  # eighths of the cube
ANGLES = (0, 10, 20, 35)  # both ends must fit on opposite faces, even at full depth
CHANNELS = np.array([0.53, 0.47, 0.38])


def dependencies():
    if (OUT / "tools").is_dir() and str(OUT / "tools") not in sys.path:
        sys.path.insert(0, str(OUT / "tools"))


def directions(rng, angles, count=WAVES):
    """Uniform solid angle in the union of antipodal cones, not uniform polar angle."""
    cutoff = np.cos(np.deg2rad(angles))
    assert any(0 < x <= 90 for x in angles) and all(0 <= x <= 90 for x in angles)
    found = []
    while sum(len(a) for a in found) < count:
        v = rng.normal(size=(max(count, 8192), 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        found.append(v[(abs(v) > cutoff).any(1)])
    return np.vstack(found)[:count]


def coefficients(seed=SEED):
    result = []
    for angles, cycles, seq in zip(CONES, CYCLES, np.random.SeedSequence(seed).spawn(2)):
        rng = np.random.default_rng(seq)
        n = directions(rng, angles)
        phase = rng.uniform(-np.pi, np.pi, len(n))
        result.append(np.column_stack((2 * np.pi * cycles * n, phase)))
    return np.stack(result)


def evaluate(pos, params, weight=POWER):
    pos = np.asarray(pos)
    y = ndtri(1.0 - DENSITY)
    for q, w in zip(params, (weight, 1 - weight)):
        y = y + np.sqrt(2 * w / len(q)) * np.cos(pos @ q[:, :3].T + q[:, 3]).sum(-1)
    return y


def sample(n=N, seed=SEED, params=None, weight=POWER, device=None):
    """Separable, batched evaluation of the exact finite plane wave sum."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if params is None:
        params = coefficients(seed)
    assert len(params) == 2 and 0 <= weight <= 1
    dtype = torch.float64
    coords = (torch.arange(n, device=device, dtype=dtype) + 0.5) / n - 0.5
    q = torch.tensor(params.reshape(-1, 4), device=device, dtype=dtype)
    a = torch.tensor([weight, 1.0 - weight], device=device, dtype=dtype)
    scale = torch.sqrt(a * 2.0 / params.shape[1]).repeat_interleave(params.shape[1])
    # Flatten Z,Y and keep X contiguous. Sum in float64 and store as float32.
    x = coords[:, None] * q[:, 0]
    xm = torch.cat((torch.cos(x) * scale, -torch.sin(x) * scale), 1).T.contiguous()
    out = np.empty((n, n, n), "f")
    for i in range(0, n, 8):
        yz = coords[i : i + 8, None, None] * q[:, 2] + coords[None, :, None] * q[:, 1] + q[:, 3]
        tmp = torch.cat((torch.cos(yz), torch.sin(yz)), 2)
        out[i : i + 8] = (
            (torch.mm(tmp.reshape(-1, xm.shape[0]), xm).reshape(-1, n, n) + float(ndtri(1 - DENSITY)))
            .float()
            .cpu()
            .numpy()
        )
    rng = np.random.default_rng(111)
    idx = rng.integers(n, size=(180, 3))
    value = evaluate((idx[:, ::-1] + 0.5) / n - 0.5, params, weight)
    np.testing.assert_allclose(value, out[tuple(idx.T)], atol=2.0e-6, rtol=1.0e-6)
    return out


def moments(angles):
    """Diagonal E[n n^T] for the disjoint cone pairs used here."""
    a = np.asarray(angles)
    assert np.sort(a)[-2:].sum() <= 90.0
    c = np.cos(np.deg2rad(a))
    z = (1.0 + c + c * c) / 3.0
    M = np.where(np.eye(3, dtype=bool), z[:, None], 0.5 * (1.0 - z[:, None]))
    return (1.0 - c) @ M / (1.0 - c).sum()


def precision():
    return np.array([(2.0 * np.pi * k) ** 2 * moments(c) for k, c in zip(CYCLES, CONES)])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    params = coefficients()
    raw = sample(params=params)
    np.save(OUT / "waves.npy", params)
    np.save(OUT / "raw.npy", raw)
    print("Parameters", params.shape, "ell (mm)", SIDE / np.sqrt(precision()))
    print("mean, SD and solid", raw.mean(), raw.std(), (raw < 0).mean())
