"""CPU local Macrofacet/Rice control for the synthetic KernelStudy camera.

Use pixel-center rays and Gauss-Legendre quadrature on every chord between
successive trilinear cell boundaries. The longest possible integration
interval is sqrt(3) * grid spacing. --order 4 checks the default order 2.
Only the first-hit probability is computed. No lighting, ray-history
conditioning, band culling, or tent-filtered camera jitter is applied.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import erfcx, ndtr


def extinction(z, dz, ell):
    """Local rate per world unit for z = mean/sigma and dz = d z / dt.

    Macrofacet.slang uses view = -direction. With constant amplitude and
    isotropic gradient deviation sigma / ell, its projected drift is -ell*dz.
    Evaluate the continuous formula with SciPy tails in double precision.
    """
    inv_sqrt_2pi = 1. / np.sqrt(2.*np.pi)
    drift = -ell*dz
    area = inv_sqrt_2pi*np.exp(-.5*drift**2) + drift*ndtr(drift)
    hazard = inv_sqrt_2pi*np.exp(-.5*z**2) / np.maximum(ndtr(z), np.finfo(float).tiny)
    far = z < -5.
    if np.any(far):
        hazard[far] = np.sqrt(2./np.pi) / erfcx(-z[far]/np.sqrt(2.))
    return hazard*np.maximum(area, 0.) / ell


def chords(origin, directions, dims):
    """Return ray IDs, midpoints and half-lengths. Coordinates are in grid
    units, directions in grid units per world length, distances in world units.
    """
    parallel = directions == 0.
    safe = np.where(parallel, 1., directions)
    lo, hi = -origin/safe, (dims-1-origin)/safe
    enter = np.maximum(0., np.where(parallel, -np.inf, np.minimum(lo, hi)).max(axis=1))
    leave = np.where(parallel, np.inf, np.maximum(lo, hi)).min(axis=1)
    outside = np.any(parallel & ((origin < 0.) | (origin > dims-1)), axis=1)
    active = np.flatnonzero((leave > enter) & ~outside)
    enter, leave = enter[active], leave[active]
    parts = [enter[:, None], leave[:, None]]
    for axis, count in enumerate(dims):
        cuts = (np.arange(1, count-1)-origin[axis]) / safe[active, axis, None]
        cuts[parallel[active, axis]] = -np.inf
        parts.append(np.clip(cuts, enter[:, None], leave[:, None]))
    ts = np.concatenate(parts, axis=1)
    ts.sort(axis=1)
    row, col = np.nonzero(ts[:, 1:] > ts[:, :-1])
    a, b = ts[row, col], ts[row, col+1]
    return active[row], .5*(a+b), .5*(b-a)


def polynomial(grid, origin, velocity, t):
    """Expand the trilinear interpolant along each ray around the cell midpoint.

    The returned coefficients give z(t+s)=a+b*s+c*s^2+d*s^3, with s in
    world units. Each z slice is bilinear in grid-space x and y.
    """
    mid = origin + velocity*t[:, None]
    cell = np.clip(np.floor(mid).astype(np.intp), 0, np.array(grid.shape[::-1])-2)
    x, y, z = (mid-cell).T
    i, j, k = cell.T
    dx, dy, dz = velocity.T

    def plane(layer):
        a = grid[layer, j, i]
        b = grid[layer, j, i+1] - a
        c = grid[layer, j+1, i] - a
        d = grid[layer, j+1, i+1] - a - b - c
        return (a + b*x + (c+d*x)*y,
                (b+d*y)*dx + (c+d*x)*dy,
                d*dx*dy)

    a, b, c = plane(k)
    e, f, g = plane(k+1)
    return (a + z*(e-a),
            b + z*(f-b) + dz*(e-a),
            c + z*(g-c) + dz*(f-b),
            dz*(g-c))


def hit_probability(grid, origin_xyz, spacing, width=384, ell=.04, order=2):
    """Square camera at (0,0,7.5), frame height 24 mm, focal length 52 mm."""
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim != 3 or min(grid.shape) < 2 or not np.isfinite(grid).all():
        raise ValueError("Expected a finite ZYX volume of normalized means")
    if (width < 1 or order < 1 or min(ell, spacing) <= 0 or
            not np.isfinite([ell, spacing]).all() or np.shape(origin_xyz) != (3,) or not np.isfinite(origin_xyz).all()):
        raise ValueError("Invalid grid transform, camera size or integration parameters")
    origin = (np.array([0., 0., 7.5])-origin_xyz)/spacing
    dims = np.array(grid.shape[::-1])
    scale = (24./52.) / width
    nodes, weights = np.polynomial.legendre.leggauss(order)
    result = np.zeros(width*width, dtype=np.float32)
    # Bound both the sorted plane crossings and polynomial scratch arrays.
    batch = max(1, 400000 // dims.sum())
    for start in range(0, len(result), batch):
        idx = np.arange(start, min(start+batch, len(result)))
        y, x = np.divmod(idx, width)
        rays = np.column_stack(((x+.5-width*.5)*scale, (width*.5-y-.5)*scale, -np.ones(len(idx))))
        rays /= spacing*np.linalg.norm(rays, axis=1, keepdims=True)
        ids, mid, radius = chords(origin, rays, dims)
        if not len(ids):
            continue
        a, b, c, d = polynomial(grid, origin, rays[ids], mid)
        tau = np.zeros_like(mid)
        for point, weight in zip(nodes, weights):
            t = point*radius
            z = ((d*t+c)*t+b)*t+a
            dz = (3*d*t+2*c)*t+b
            tau += weight*extinction(z, dz, ell)
        optical = np.bincount(ids, weights=tau*radius, minlength=len(idx))
        result[idx] = -np.expm1(-optical)
    return result.reshape(width, width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--ell", type=float, default=.04)
    parser.add_argument("--order", type=int, default=2)
    args = parser.parse_args()
    with np.load(args.grid) as archive:
        spacing = float(archive["spacing"])
        image = hit_probability(archive["u"], archive["origin_xyz"], spacing, args.width, args.ell, args.order)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.save(args.out, image)
    print(f"{args.out}  mean P(hit) {image.mean(dtype=np.float64):.9f}  ell {args.ell:g}  "
          f"Gauss points per cell chord {args.order}  max chord {np.sqrt(3.)*spacing:.6g}")
