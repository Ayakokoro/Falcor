"""Validate transfer to an independent ensemble of screened 500^3 specimens."""

import argparse
import time

import numpy as np
import torch
from Design import ANGLES, THICK, OUT, SEED, dependencies, sample
from Measure import Probe, front, offsets, write
from Screen import R, unpack, grow

dependencies()
import cc3d  # noqa: E402 - prefer the local wheel installed by the experiment

FOLDER = OUT / "cohort"
FIRST = 39001
COUNT = 32


def grow_gpu(mask):
    a = torch.as_tensor(~mask, device="cuda", dtype=torch.uint8) * (R * R + 1)
    for ax in range(3):
        x = a.transpose(0, ax)
        y = x.clone()
        for i in range(1, R + 1):
            torch.minimum(y[i:], x[:-i] + i * i, out=y[i:])
            torch.minimum(y[:-i], x[i:] + i * i, out=y[:-i])
        a = y.transpose(0, ax)
    return (a <= R * R).contiguous().cpu().numpy()


def largest(a):
    lab, n = cc3d.connected_components(a, connectivity=6, return_N=True, binary_image=True)
    if not n:
        raise ValueError("Empty phase")
    if n == 1:
        return a
    count = cc3d.statistics(lab, no_slice_conversion=True)["voxel_counts"]
    return lab == (np.argmax(count[1:]) + 1)


def screen(raw):
    solid = grow_gpu(largest(~grow_gpu(~raw)))
    void = grow_gpu(largest(~grow_gpu(solid)))
    return ~largest(~largest(~void))


def validate():
    rng = np.random.default_rng(SEED)
    for k in [0.0, 0.002, 0.08, 1.0]:
        a = rng.random((53, 87, 123)) < k
        np.testing.assert_array_equal(grow(a), grow_gpu(a))
    b = np.load(OUT / "raw.npy", mmap_mode="r") < 0.0
    np.testing.assert_array_equal(screen(b), unpack())
    print("Exact match to CPU screening for full specimen", SEED)


def one(seed, side):
    start = time.perf_counter()
    raw = sample(seed=seed) < 0.0
    field_time = time.perf_counter() - start
    obj = screen(raw)
    screen_time = time.perf_counter() - start - field_time
    # Both phases must cross the sample in all three directions.
    for a in (obj, ~obj):
        assert all(v[0].any() and v[-1].any() for v in (a.swapaxes(0, ax) for ax in range(3)))
    p = Probe(raw)
    q = Probe(obj)
    rng = np.random.default_rng(719951 + seed)
    rows = []
    for angle in ANGLES:
        for t in THICK:
            uv = offsets(rng, side)
            pair = []
            for probe in (p, q):
                x = front(probe, uv, t / 8, angle)
                pair.append(float(np.mean(x[:, 7] >= x[:, 6])))
            rows.append(dict(seed=seed, angle=angle, eighth=t, rays=len(uv), raw=pair[0], screen=pair[1]))
    np.savez(
        FOLDER / f"{seed}.npz",
        raw=[x["raw"] for x in rows],
        screen=[x["screen"] for x in rows],
        density_raw=raw.mean(),
        density=obj.mean(),
        flipped=(raw != obj).mean(),
        seed=seed,
        rays=side * side,
    )
    print(
        seed,
        "field",
        round(field_time, 1),
        "screen",
        round(screen_time, 1),
        "total",
        round(time.perf_counter() - start, 1),
        "T 6.35 mm",
        rows[1]["screen"],
    )


def aggregate(count=COUNT):
    from Benchmark import read

    table = read(OUT / "parallel.csv")
    keys = [(a, t) for a in ANGLES for t in THICK]
    cells = []
    records = []
    for seed in range(FIRST, FIRST + count):
        with np.load(FOLDER / f"{seed}.npz") as f:
            assert int(f["seed"]) == seed
            cells.append(np.array([f["raw"], f["screen"]]))
            for i, (a, t) in enumerate(keys):
                records.append(
                    dict(
                        seed=seed,
                        angle=a,
                        eighth=t,
                        raw=float(f["raw"][i]),
                        screen=float(f["screen"][i]),
                        solid=float(f["density"]),
                        flipped=float(f["flipped"]),
                        rays=int(f["rays"]),
                    )
                )
    write(records, OUT / "samples.csv")
    batch = np.stack(cells) * 100.0
    rows = []
    # Resample whole volumes. Offsets within one specimen are correlated.
    rng = np.random.default_rng(81683)
    indices = rng.integers(count, size=(10000, count))
    means = batch[indices].mean(1)
    ref = batch.mean(0)
    for i, (a, t) in enumerate(keys):
        row = dict(angle=a, eighth=t, count=count)
        for j, k in enumerate(("raw", "screen")):
            lo, hi = np.percentile(means[:, j, i], [2.5, 97.5])
            row.update({k: ref[j, i], k + "_low": lo, k + "_high": hi, k + "_sd": batch[:, j, i].std(ddof=1)})
        rows.append(row)
    write(rows, OUT / "cohort.csv")
    results = []
    for level in ("design", "0"):
        loss = {}
        for method in ("macro", "single", "dual"):
            subset = [r for r in table if (r["level"], r["method"]) == (level, method)]
            assert [(int(r["angle"]), int(r["eighth"])) for r in subset] == keys
            pred = 100.0 * np.array([float(r["estimate"]) for r in subset])
            # Evaluate a homogeneous material model against the specimen mean,
            # and separately retain errors against individual realizations.
            e = np.abs(ref[1] - pred).mean()
            e0 = np.abs(ref[0] - pred).mean()
            per_object = np.abs(batch[:, 1] - pred).mean(1)
            boot = np.abs(means[:, 1] - pred).mean(1)
            loss[method] = e, boot, per_object
            q = np.percentile(boot, [2.5, 97.5])
            results.append(
                dict(
                    level=level,
                    method=method,
                    raw_pp=e0,
                    screen_pp=e,
                    lower=q[0],
                    upper=q[1],
                    per_object_mae=per_object.mean(),
                )
            )
        a, b = loss["macro"], loss["dual"]
        gain = np.percentile(a[1] - b[1], [2.5, 97.5])
        results.append(
            dict(
                level=level,
                method="macro-dual",
                screen_pp=a[0] - b[0],
                lower=gain[0],
                upper=gain[1],
                per_object_mae=(a[2] - b[2]).mean(),
            )
        )
        print(level, "paired advantage / pp", a[0] - b[0], gain)
    write(results, OUT / "cohort-scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=COUNT)
    p.add_argument("--side", type=int, default=160)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--resume", action="store_true", help="Reuse completed seeds for the same design")
    args = p.parse_args()
    FOLDER.mkdir(exist_ok=True, parents=True)
    if not args.summary:
        validate()
        for seed in range(FIRST, FIRST + args.count):
            path = FOLDER / f"{seed}.npz"
            if args.resume and path.exists():
                with np.load(path) as f:
                    if int(f["rays"]) == args.side**2:
                        continue
            one(seed, args.side)
    aggregate(args.count)
