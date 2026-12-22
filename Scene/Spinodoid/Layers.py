"""Illustrative FFF layer check. No slicer, extrusion or mechanics is simulated."""

import numpy as np
from scipy import ndimage as ndi

from Design import OUT, SIDE, N
from Measure import write
from Screen import R, unpack

PITCH = SIDE / N
LAYER = 0.1  # mm, selected for this diagnostic
LAYERS = round(SIDE / LAYER)


def dilate(a, r):
    # Exact Euclidean disk in each XY section, no connection across layers.
    d = (~a).astype(np.uint8) * (r * r + 1)
    for axis in (1, 2):
        x = d.swapaxes(axis, 0)
        y = x.copy()
        for i in range(1, r + 1):
            np.minimum(y[i:], x[:-i] + i * i, out=y[i:])
            np.minimum(y[:-i], x[i:] + i * i, out=y[:-i])
        d = y.swapaxes(axis, 0)
    return d <= r * r


def inspect(section):
    # Keep exterior air, including at cut edges. Count cross-sections not
    # coverable by a deposited disk contained entirely in a single layer.
    cover = []
    below = []
    for i in range(0, len(section), 16):
        a = section[i : i + 16]
        pad = np.pad(a, ((0, 0), (R, R), (R, R)))
        covered = dilate(~dilate(~pad, R), R)[:, R:-R, R:-R]
        assert not (covered & ~a).any()
        cover.append(np.sum(a & ~covered, axis=(1, 2)))
        # Nominal 45 degrees. Round the lateral allowance to two pixels.
        below.append(dilate(a, round(LAYER / PITCH)))
    missed = np.concatenate(cover).sum() / section.sum()
    return np.concatenate(below), missed


def support(section, below, thin, axis):
    unsupported = []
    islands = 0
    largest = 0
    for a, b in zip(section[1:], below[:-1]):
        unsupported.append(np.count_nonzero(a & ~b))
        lab, k = ndi.label(a)
        count = np.bincount(lab.ravel(), minlength=k + 1)
        count[0] = 0
        count[lab[a & b]] = 0
        islands += np.count_nonzero(count)
        largest = max(largest, int(count.max()))
    return dict(
        axis=axis,
        layer_mm=LAYER,
        support_allowance_mm=PITCH * round(LAYER / PITCH),
        uncovered_pct=100.0 * thin,
        unsupported_pct=100.0 * sum(unsupported) / section[1:].sum(),
        unsupported_islands=islands,
        largest_island_mm2=largest * PITCH**2,
    )


if __name__ == "__main__":
    solid = unpack()
    rows = []
    idx = np.floor((np.arange(LAYERS) + 0.5) * N / LAYERS).astype(int)
    for label, ax in [("Z", 0), ("Y", 1), ("X", 2)]:
        binary = np.ascontiguousarray(solid.swapaxes(0, ax)[idx])
        touch, thin = inspect(binary)
        for sign, step in [("+", 1), ("-", -1)]:
            result = support(binary[::step], touch[::step], thin, sign + label)
            print(result)
            rows.append(result)
    write(rows, OUT / "layers.csv")
