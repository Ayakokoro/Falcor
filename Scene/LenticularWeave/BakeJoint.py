"""Joint 3D grid for the two-scale pleated cloth. Uses the actual clipped OBJ albedo observations."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from Generate import FOLDS, HERE, HEIGHT, WIDTH, THICKNESS, YARNS, YARN_SLOPE, asset_dir, fit, profile

sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import JointGPIS as joint


def weave(path, sample_file, n, slope=YARN_SLOPE, local_output=None, coupled=True):
    """Replace an undersampled distance transform by the known two-band height decomposition.

    The two faces of the slab are represented by the same trilinear mean. The kink
    at the midplane must be a node plane even for a cell wider than the thickness.
    """
    _, _, _, samples = joint.observations(sample_file)
    x, y, _ = profile(yarn_slope=slope)
    params = fit(x, y)
    h = WIDTH/(n-1)
    half_y = int(np.ceil(.5*THICKNESS/h)) + 1
    nz = int(np.ceil(HEIGHT/h)) + 1
    dims = (n, 2*half_y+1, nz)
    origin = np.array([-WIDTH/2, -THICKNESS/2-half_y*h, -(nz-1)*h/2])
    yy = origin[1] + np.arange(dims[1])*h
    mean = np.broadcast_to(np.maximum(yy, -THICKNESS-yy)[None,:,None], dims[::-1])
    seam_x = x[::YARNS]
    seam_y = y[::YARNS]
    seam_y = seam_y - .5*(seam_y.min()+seam_y.max())
    slopes = np.diff(seam_y)/np.diff(seam_x)

    def batches():
        for i in range(0, len(samples), 32768):
            b = samples[i:i+32768]
            # The four boundary walls are clipped by the ray box. Both broad
            # faces are retained. Project dA to dx dz for height statistics.
            b = np.asarray(b[np.abs(b[:, 4]) > 0.], np.float64)
            pos = (b[:, :3]-origin)/h
            front = b[:, 4] > 0.
            # Don't create spurious support by an FP32 rounding error on the back plane.
            pos[~front, 1] = (-THICKNESS-origin[1])/h
            pos[~front, 1] = np.round(pos[~front, 1], 10)
            xx = b[front, 0]
            seg = np.clip(np.searchsorted(seam_x, xx, side="right")-1, 0, len(slopes)-1)
            long = np.zeros((len(b),4))
            short = np.zeros_like(long)
            long[front,0] = -np.interp(xx, seam_x, seam_y)/h
            long[front,1] = -slopes[seg]
            short[front,0] = -b[front,1]/h - long[front,0]
            short[front,1] = b[front,3]/b[front,4] - long[front,1]
            yield pos, b[:,9]*np.abs(b[:,4]), np.column_stack((short, long)), b[:,6:9]

    # Preserve resolvable scale separation, even when many waves fit into a
    # single voxel. Bound unobserved transverse directions by the reference eta.
    bounds = [(.6*params[key]/h, params[key]/(h*params["eta"])) for key in ("ell_s", "ell_l")]
    keys, geo, mat = joint.fit_nodes(batches, dims, h, ridge=.0005, min_sigma=.1*params["ell_s"]/h,
                                     length_bounds=bounds, projection=None, coupled=coupled)
    if local_output:
        joint.write_grid(local_output / path.name, origin, h, mean, (keys, geo, mat), band=4., ground=-.05)
    joint.project_intercepts(batches, np.array(dims), keys, mat, .005)
    stats = joint.write_grid(path, origin, h, mean, (keys, geo, mat), band=4., ground=-.05)
    stats.update(surface_samples=len(samples), pitch=WIDTH/FOLDS, yarn_slope=slope, coupled=coupled)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[201, 101, 51], help="Nodes across X")
    parser.add_argument("--yarn-slope", type=float, default=YARN_SLOPE)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--independent", action="store_true",
                        help="Fit position-only logit albedo with the same trilinear projection, for comparison")
    parser.add_argument("--local-output", type=Path, help="Also keep the local fit before trilinear projection")
    parser.add_argument("--observations", type=Path, help="Reuse a JSM1 export for this exact profile")
    parser.add_argument("--samples-per-cell", type=int, default=24)
    args = parser.parse_args()
    if min(args.resolutions) < 3 or args.yarn_slope <= 0.:
        parser.error("Use positive short slope and at least three nodes")
    if args.independent and (args.output.resolve() == HERE or
                             (args.local_output and args.local_output.resolve() == HERE)):
        parser.error("Use a separate output directory for the independent-material control")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.local_output and args.local_output.resolve() == args.output.resolve():
        parser.error("Choose a separate directory for the local fit")
    with tempfile.TemporaryDirectory() as td:
        src = args.observations
        if src is None:
            folder = HERE if args.yarn_slope == YARN_SLOPE else asset_dir(args.yarn_slope)
            src = Path(td) / "cloth.jsm"
            # This asset supplies its own implicit mean. Only the surface part
            # of the JSM1 stream is used. Sample the same surface for all LODs.
            joint.extract(folder / "LenticularWeave.obj", src, 5, max(args.resolutions)-1,
                          args.samples_per_cell, 0.)
        for n in args.resolutions:
            prefix = "Joint" if args.yarn_slope == YARN_SLOPE else f"Joint-yarn{args.yarn_slope:g}"
            stats = weave(args.output / f"{prefix}-{n}.gpis", src, n, args.yarn_slope, args.local_output,
                          coupled=not args.independent)
            print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
