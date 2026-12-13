"""CPU reference for transmission along matching edges of two perforations.

The ray follows two zero-mean wall intervals separated by positive air.
Only the intervals (including both ends) are tested. The scale sigma
cancels in the sign tests and the gap parameter is center-to-center.
"""
import json
import math
from pathlib import Path

import numpy as np


SAMPLES = 1 << 21
BATCH = 4096
SEED = 20261213
OUTPUT = Path(__file__).resolve().parents[2] / "build/PerforatedLayers/correlation/reference.json"


def reference(ell, thickness=2/9, gap=.7):
    """Estimate P(hit rear | cleared front) using the joint SE covariance."""
    if not (0 < ell < math.inf and 0 < thickness < gap < math.inf):
        raise ValueError("Expected a positive length scale and two separated plates")
    # At least 24 intervals per correlation length. Reuse every second
    # node of each sample for a paired convergence check at half density.
    steps = max(16, 2 * math.ceil(12 * thickness / ell))
    t = np.linspace(0., thickness, steps + 1)
    positions = np.concatenate([t, t + gap])
    kernel = np.exp(-.5 * ((positions[:, None] - positions[None, :]) / ell)**2)

    # Closely spaced SE samples have a nearly singular covariance. Keep
    # resolved eigendirections instead of perturbing the diagonal with noise.
    eig, vec = np.linalg.eigh(kernel)
    keep = eig > eig[-1] * 1.e-14
    factor = np.ascontiguousarray(vec[:, keep] * np.sqrt(eig[keep]))
    if np.max(np.abs(factor @ factor.T - kernel)) > 1.e-10:
        raise ArithmeticError("Unresolved GP covariance")

    rng = np.random.default_rng(SEED)
    front = back = both = coarse_front = coarse_both = 0
    for _ in range(SAMPLES // BATCH):
        positive = (factor @ rng.standard_normal((factor.shape[1], BATCH)) > 0)
        walls = positive.reshape(2, steps + 1, BATCH)
        a, b = walls.all(axis=1)
        front += np.count_nonzero(a)
        back += np.count_nonzero(b)
        both += np.count_nonzero(a & b)
        a, b = walls[:, ::2].all(axis=1)
        coarse_front += np.count_nonzero(a)
        coarse_both += np.count_nonzero(a & b)

    if not front:
        raise ArithmeticError("No ray cleared the first plate")
    conditional = 1 - both / front
    return dict(front=front / SAMPLES, back=back / SAMPLES, both=both / SAMPLES,
                conditional=conditional, se=math.sqrt(conditional*(1-conditional)/front),
                discretization=abs(conditional - (1 - coarse_both / coarse_front)))


if __name__ == "__main__":
    from ValidateLayerCorrelation import PROBES

    data = {}
    for name, sigma, ell, gap in PROBES:
        row = reference(ell, gap=gap)
        print(name, row, flush=True)
        data[name] = dict(row, ell=ell, gap=gap, samples=SAMPLES)
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
