"""Bake padded grids of local GPIS means and mixing angles for the Sunrise cloud.

The local fit uses exactly the fixedD objective and candidates from FitTwoScaleCloud.
The resulting files also support independent evaluation of the interpolated field.
"""
import argparse
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import distance_transform_edt

if __package__:
    from .FitTwoScaleCloud import ROOT, curve_table, delta, features, grid_fit, read
else:
    from FitTwoScaleCloud import ROOT, curve_table, delta, features, grid_fit, read
OUTPUT = ROOT.parent / "spatial-pair"
ELL_SHORT = .021
ELL_LONG = .336
AMPLITUDE = .085
U_VACUUM = 4.


def write_cloud(path, u, theta, origin_xyz, spacing, ell_short, ell_long, amplitude):
    """Write GPC1 and its equivalent NumPy archive. Maps are ZYX, x contiguous."""
    path = Path(path).with_suffix(".cloudpair")
    u = np.ascontiguousarray(u, dtype="<f4")
    theta = np.ascontiguousarray(theta, dtype="<f4")
    origin = np.asarray(origin_xyz, dtype="<f4")
    scales = np.array([spacing, ell_short, ell_long, amplitude], dtype="<f4")
    if u.ndim != 3 or theta.shape != u.shape or min(u.shape) < 2:
        raise ValueError("Expected two identically sized ZYX volumes with at least two nodes per dimension")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected finite XYZ grid origin")
    if not np.isfinite(scales).all() or min(scales) <= 0 or ell_short > ell_long:
        raise ValueError("Expected positive scales with ordered correlation lengths")
    if not np.isfinite(u).all() or not np.isfinite(theta).all() or theta.min() < 0 or theta.max() > np.float32(np.pi/2):
        raise ValueError("Invalid field or mixing angle")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4s3I7f", b"GPC1", *u.shape[::-1], *origin, *scales))
        u.tofile(stream)
        theta.tofile(stream)
    np.savez_compressed(path.with_suffix(".npz"), u=u, theta=theta, origin_xyz=origin, spacing=scales[0],
                        ell_short=scales[1], ell_long=scales[2], amplitude=scales[3])


def bake(folder, source, output):
    cloud = source + "_16.npz"
    src, shape, distances, _ = read(folder, cloud)
    width = float(distances[-1])
    if not np.allclose(distances, np.arange(17) * ELL_SHORT):
        raise ValueError("Expected a block spanning 16 short correlation lengths")
    with np.load(folder / cloud) as data:
        # Interior nodes are block centers, with one extra node on either end.
        origin = data["origin_xyz"] - .5 * width
    with np.load(folder / "lut_train.npz") as lut:
        curves, params, u = curve_table(lut, width)
    fixed = np.isclose(params[:, 0], ELL_SHORT) & ((params[:, 2] == 0) | np.isclose(params[:, 1], ELL_LONG))
    table = curves[fixed]
    shares = params[fixed, 2]
    if len(shares) < 2 or np.count_nonzero(shares == 0) != 1:
        raise ValueError("Missing fixed-scale profiles")
    # Fit one profile per block to the six axial prefix curves and to the
    # three mean midpoint covariances. Match the same active mask as fixedD.
    avg = src.mean(axis=2).mean(axis=1)
    active = avg[:, -1] < 1. - 1.e-10
    if not active.any():
        raise ValueError("No nonempty cloud blocks")
    target = np.column_stack((avg[active, 1:], 4. * delta(src)[active].mean(axis=1)))

    def fit(group):
        g, i, t = grid_fit(target, table, group, 1.)
        pred = (1. - t[:, None])*table[g, i] + t[:, None]*table[g, i+1]
        loss = ((features(pred, 1.) - target)**2).sum(axis=1).mean() / 16.
        return loss, u[i] + t*(u[i+1] - u[i]), shares[g]

    # Refit the mean at each fixed share before selecting the global optimum.
    candidates = [fit(shares == w) for w in shares]
    single = candidates[np.flatnonzero(shares == 0)[0]]
    constant = min(candidates, key=lambda result: result[0])
    pair = fit(np.ones_like(shares, dtype=bool))
    valid = np.pad(active.reshape(shape), 1)
    # An angle is undefined at a vacuum node. Extend from the closest
    # observed node so angle interpolation does not introduce another scale.
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    for name, (loss, fitted, w) in (("single", single), ("constant", constant), ("pair", pair)):
        means = np.full(valid.shape, U_VACUUM)
        means[valid] = np.minimum(fitted, U_VACUUM)
        angle = np.zeros_like(means)
        angle[valid] = np.arcsin(np.sqrt(w))
        angle = angle[tuple(nearest)]
        write_cloud(output / name, means, angle, origin, width, ELL_SHORT, ELL_LONG, AMPLITUDE)
        print(name, "blocks", len(w), "train loss", loss, "median w", np.median(w),
              "nonzero share", np.mean(w > 0), "mean range", means.min(), means.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--source", choices=("filtered", "raw"), default="filtered")
    parser.add_argument("--output", type=Path, help="Defaults to spatial-pair or spatial-pair/raw")
    args = parser.parse_args()
    output = args.output or (OUTPUT if args.source == "filtered" else OUTPUT / args.source)
    bake(args.folder, args.source, output)

