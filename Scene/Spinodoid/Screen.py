"""Resolution-aware two-phase screening and connectivity diagnostics."""

import json
import time
import numpy as np
from scipy import ndimage as ndi

from Design import OUT, DIR, SIDE, N, SEED, BEAD, POWER, DENSITY, CYCLES, WAVES, CONES

R = int(np.ceil(BEAD * N / (2.0 * SIDE)))
ARCHIVE = DIR / "Specimen.npz"


def grow(mask, r=R):
    """Exact digital Euclidean offset, with the exterior left unspecified.

    The truncated squared EDT is separable. Outside the cube a phase may
    continue to the boundary, as if this were cut from a larger specimen.
    """
    assert r * r * 2 + 1 < 256 and mask.dtype == bool and mask.ndim == 3
    a = (~mask).astype(np.uint8) * (r * r + 1)
    for ax in range(3):
        x = a.swapaxes(0, ax)
        y = x.copy()
        for i in range(1, r + 1):
            np.minimum(y[i:], x[:-i] + i * i, out=y[i:])
            np.minimum(y[:-i], x[i:] + i * i, out=y[:-i])
        a = y.swapaxes(ax, 0)
    return a <= r * r


def component(mask, stats=None, key=None):
    """Keep only the largest face-connected set and optionally log its reach."""
    lab, count = ndi.label(mask, structure=ndi.generate_binary_structure(3, 1))
    if not count:
        raise ValueError("Empty phase")
    size = np.zeros(count + 1, np.int64)
    for i in range(0, len(mask), 16):
        size += np.bincount(lab[i : i + 16].ravel(), minlength=count + 1)
    main = np.argmax(size[1:]) + 1
    keep = lab == main
    if stats is not None:
        reach = [bool(x[0].any() and x[-1].any()) for x in (keep.swapaxes(0, ax) for ax in (2, 1, 0))]
        stats[key] = dict(
            components=int(count),
            largest=float(size[main] / size[1:].sum()),
            fraction=float(size[1:].sum() / mask.size),
            spans_xyz=reach,
        )
        print(key, stats[key], flush=True)
    return keep


def unpack(path=ARCHIVE):
    with np.load(path) as f:
        assert f["n"] == N and f["side"] == SIDE
        return np.unpackbits(f["bits"], count=N**3).reshape(N, N, N).view(bool)


def check():
    rng = np.random.default_rng(7353)
    for r in (1, R):
        kernel = sum(a * a for a in np.ogrid[tuple(slice(-r, r + 1) for _ in range(3))]) <= r * r
        for p in (0.0, 0.005, 0.04, 1.0):
            a = rng.random((17, 23, 29)) < p
            np.testing.assert_array_equal(grow(a, r), ndi.binary_dilation(a, kernel, border_value=0))


def main():
    check()
    t = time.perf_counter()
    DIR.mkdir(exist_ok=True)
    data = dict(
        side=SIDE,
        n=N,
        seed=SEED,
        density=DENSITY,
        power=POWER,
        cycles=CYCLES,
        cones=CONES,
        waves=WAVES,
        nozzle=BEAD,
        radius=R,
        diameter=2 * R * SIDE / N,
    )
    raw = np.load(OUT / "raw.npy", mmap_mode="r") < 0.0
    component(raw, data, "raw_solid")
    component(~raw, data, "raw_void")
    # Opening and closing using the largest surviving connected cores.
    solid = grow(component(~grow(~raw), data, "solid_core"))
    data["removed_open"] = float((raw & ~solid).sum() / raw.sum())
    assert not (solid & ~raw).any()
    void = grow(component(~grow(solid), data, "void_core"))
    assert not (void & solid).any()
    clean = component(~void)
    clean = ~component(~clean)
    for key, a in [("solid", clean), ("void", ~clean)]:
        keep = component(a, data, key)
        assert np.array_equal(keep, a)
        core = component(~grow(~a), data, "final_core_" + key)
        data["uncovered_" + key] = float((a & ~grow(core)).sum() / a.sum())
        print(key, "outside connected ball cover", data["uncovered_" + key])
    data.update(
        flipped=float((raw != clean).mean()),
        lost=float((raw & ~clean).mean()),
        added=float((~raw & clean).mean()),
    )
    np.savez_compressed(ARCHIVE, bits=np.packbits(clean), n=N, side=SIDE, seed=SEED)
    np.testing.assert_array_equal(unpack(), clean)
    (OUT / "screen.json").write_text(json.dumps(data, indent=2) + "\n")
    print("changed", data["flipped"], "elapsed", time.perf_counter() - t)


if __name__ == "__main__":
    main()
