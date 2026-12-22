"""Map homogeneous or spatially learned spinodoid fields to Falcor JGP1."""

import sys
import numpy as np
from scipy.special import ndtri

from Design import DIR, ROOT, POWER, DENSITY, N, THICK, CHANNELS, precision

sys.path.insert(0, str(ROOT / "scripts"))
import JointGPIS as joint

sys.path.pop(0)

MODES = {"macro": 0, "single": 1, "dual": 2}


def initial(method, n=1):
    """Match variance and projected gradient variance of the random waves."""
    ql, qs = precision() / N**2
    angle = np.arcsin(np.sqrt(POWER))
    if method != "dual":
        qs = ql = POWER * ql + (1.0 - POWER) * qs
        angle = 0.0
    v = np.r_[ndtri(1.0 - DENSITY), angle, qs, ql].astype("f")
    return np.broadcast_to(v, (n + 1,) * 3 + (8,)).copy()


def export(grid, path):
    nz, ny, nx = np.array(grid.shape[:3]) - 1
    assert nx == ny and nz <= nx
    g = grid.reshape(-1, 8)
    p = np.zeros((len(g), 14), "f")
    p[:, 0] = 1.0 / N
    p[:, 1] = g[:, 1]
    p[:, 2:5] = N * N * g[:, 2:5]
    p[:, 8:11] = N * N * g[:, 5:8]
    rgb = np.zeros((len(g), 36), "f")
    rgb[:, :3] = CHANNELS
    rgb[:, 3:6] = np.log(CHANNELS / (1.0 - CHANNELS))
    # Center the cut slab, keeping identical physical scale and entry plane.
    return joint.write_grid(
        path, [-0.5, -0.5, -0.5 * nz / nx], 1.0 / nx, grid[..., 0] / N, (np.arange(len(g)), p, rgb)
    )


def slabs(grid, name, folder=DIR):
    folder.mkdir(exist_ok=True, parents=True)
    n = len(grid) - 1
    assert grid.shape == (n + 1, n + 1, n + 1, 8)
    if n == 1:
        assert (grid == grid[0, 0, 0]).all()
        n = 8
        grid = np.broadcast_to(grid[0, 0, 0], (n + 1,) * 3 + (8,))
    assert n % 8 == 0
    for eighth in THICK:
        block = grid[-(n * eighth // 8 + 1) :]
        export(block, folder / f"{name}-d{eighth}.gpis")


if __name__ == "__main__":
    # Identical dual-lobe file for both passes. The single is the unique
    # single Gaussian with the same local covariance Hessian.
    slabs(initial("dual"), "design")
    slabs(initial("single"), "matched")
    print("Exported equal-local-moment controls")
