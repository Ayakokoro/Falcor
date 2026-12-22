"""Evaluate both Falcor's native images and independent parallel test rays."""

import argparse
import csv
import time
import numpy as np

from Design import ANGLES, THICK, OUT
from Measure import Probe, unpack, write, offsets, front
from Volume import MODES, initial

LEVELS = ("design", "0", "8", "16")


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def truth():
    result = {}
    for name in ("reference", "ensemble"):
        for row in read(OUT / (name + ".csv")):
            key = int(row["angle"]), int(row["eighth"])
            result.setdefault(key, {}).update({k: float(v) for k, v in row.items()})
    return result


def field(method, level):
    # The offline macro surrogate consumes the effective Q, while the actual
    # native Macrofacet renderer receives the same two-band file as Lattice.
    if level == "design":
        return initial(method)
    return np.load(OUT / f"{method}-{level}.npy")


def tile(a, side=8):
    h, w = a.shape
    return a.reshape(side, h // side, side, w // side).mean((1, 3))


def parallel(args):
    """Area-mean, spatial and proper-scoring losses. No image-based fitting."""
    import torch
    from Evaluate import predict

    probe = Probe(unpack())
    tab = truth()
    rng = np.random.default_rng(764318)
    batches = []
    for a, t in tab:
        uv = offsets(rng, args.size)
        batches.append(front(probe, uv, t / 8, a))
    # The exit itself is excluded. The voxel at an exact internal Z boundary
    # on the far side belongs to the removed portion of the cube.
    Y = np.stack([x[:, 7] >= x[:, 6] for x in batches]).reshape(-1, args.size, args.size)
    rays = torch.from_numpy(np.concatenate(batches)).cuda()
    output = {"gt": Y}
    rows = []
    for level in args.levels:
        for method, mode in MODES.items():
            start = time.perf_counter()
            g = field(method, level)
            grid = g[None, ...]
            uniform = level in ("design", "0")
            pairs = args.uniform_pairs if uniform else args.pairs
            step = 0.2 if uniform else 0.4
            p = predict(grid, rays, mode, pairs, step, 201362)
            p = p.cpu().numpy().reshape(-1, args.size, args.size, 2).astype(float)
            assert np.isfinite(p).all() and p.min() >= -1.0e-6 and p.max() <= 1.0 + 1.0e-6
            output[f"{method}-{level}"] = p.mean(-1).astype("f")
            for i, (a, t) in enumerate(tab):
                u, v = p[i].transpose(2, 0, 1)
                target = tab[(a, t)]["wave"] if level in ("design", "0") else tab[(a, t)]["screen"]
                z = 0.5 * (u + v)
                ref = Y[i]
                row = dict(
                    level=level,
                    method=method,
                    angle=a,
                    eighth=t,
                    reference=target,
                    estimate=z.mean(),
                    error_pp=100 * (z.mean() - target),
                    sample_area=ref.mean(),
                    area_mae_pp=100 * abs(z.mean() - target),
                    pairs=pairs if mode else 0,
                    step=step,
                )
                row.update(
                    brier=np.mean((u - ref) * (v - ref)) if level not in ("design", "0") else "",
                    tile_rmse_pp=100 * np.sqrt(max(0.0, (tile(u - ref) * tile(v - ref)).mean()))
                    if level not in ("design", "0")
                    else "",
                )
                rows.append(row)
            print(
                level,
                method,
                "MAE pp",
                round(float(np.mean([r["area_mae_pp"] for r in rows[-len(tab) :]])), 4),
                "sec",
                round(time.perf_counter() - start, 2),
            )
    np.savez_compressed(OUT / "parallel.npz", **output)
    write(rows, OUT / "parallel.csv")


def native(args):
    tab = truth()
    rows = []
    for level in args.levels:
        for method in MODES:
            for a, t in tab:
                name = f"{method}-{level}-{a}-{t}"
                with np.load(OUT / args.camera / f"ref-{a}-{t}.npz") as gt:
                    ref, roi = gt["image"].astype(float), gt["roi"]
                    camera = gt["settings"]
                with np.load(OUT / args.native / (name + ".npz")) as src:
                    assert not bool(src["reflect"])
                    np.testing.assert_allclose(camera, [src["width"], src["span"], src["range"], a, t])
                    u = src["image"].astype(float)
                    spp = int(src["spp"])
                assert np.isfinite(u).all() and u.shape == ref.shape
                # The ensemble target is from parallel rays. For the individual
                # object use the matched pinhole DDA image in the exact same ROI.
                homogeneous = level in ("design", "0")
                target = tab[(a, t)]["wave"] if homogeneous else ref[roi].mean()
                error = u[roi].mean() - target
                area = tile(roi, 16)
                diff = tile((u - ref) * roi, 16)
                # Weighted MAE on the valid region of a 16 x 16 image grid.
                local = 100.0 * abs(diff).sum() / area.sum()
                se = np.sqrt(max(0.0, np.mean(u[roi] * (1.0 - u[roi])) / (spp - 1) / roi.sum()))
                rows.append(
                    dict(
                        level=level,
                        method=method,
                        angle=a,
                        eighth=t,
                        width=u.shape[1],
                        spp=spp,
                        reference=target,
                        estimate=u[roi].mean(),
                        error_pp=100.0 * error,
                        area_mae_pp=100.0 * abs(error),
                        tile_mae_pp="" if homogeneous else local,
                        pixels=int(roi.sum()),
                        mc_se_pp=100.0 * se,
                    )
                )
    write(rows, OUT / "native.csv")


def summarize():
    summary = []
    for path in ("parallel", "native"):
        rows = read(OUT / (path + ".csv"))
        for level in LEVELS:
            for method in MODES:
                sub = [r for r in rows if r["level"] == level and r["method"] == method]
                if not sub:
                    continue
                assert len(sub) == len(ANGLES) * len(THICK)
                row = dict(test=path, level=level, method=method)
                for field in ("area_mae_pp", "brier", "tile_rmse_pp", "tile_mae_pp", "mc_se_pp"):
                    row[field] = np.mean([float(x[field]) for x in sub]) if sub[0].get(field) else ""
                summary.append(row)
                print(path, level, method, *[round(float(v), 5) for v in list(row.values())[3:] if v != ""])
    write(summary, OUT / "scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", default="all", choices=("all", "parallel", "native", "summary"))
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--uniform-pairs", type=int, default=384)
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    p.add_argument("--camera", default="camera")
    p.add_argument("--native", default="native")
    args = p.parse_args()
    if args.mode in ("parallel", "all"):
        parallel(args)
    if args.mode in ("native", "all"):
        native(args)
    if args.mode in ("all", "summary"):
        summarize()
