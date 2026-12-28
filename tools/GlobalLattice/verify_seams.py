"""CPU check of both one-sided FCC jets at coarse/fine tile faces.

Run python -B tools/GlobalLattice/verify_seams.py with NumPy. Random
coefficients isolate M6 continuity from RNG, filtering and 3-sigma culling.
Coordinates use units of the finest Cartesian pitch, gradients world units.
"""
import numpy as np

from basis import BITS, D, EXP, NORMALS, monomial, tables
from verify_multilevel import PITCH, stencil


SIDE, WIDTH, LEVELS = 32, 4, 4
EX = np.array([1, 0, 0])
# Independent scatter form of the M6 refinement mask, derived by splitting
# all six segments. The GPU gathers 4 or 5 parents per child instead.
V = D @ np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
MASK = np.unique(BITS @ V - V.sum(0)//2 + EX, axis=0, return_counts=True)


def build(rng, axis, ell):
    # Monotone profiles: the minimum of each expanded tile sits at its
    # leftmost sample. Include the extra boundary sample used by reduceBricks.
    start = np.arange(0, SIDE, WIDTH)
    tags = np.zeros_like(start)
    for m in range(1, LEVELS):
        radius = max(1, 2**m // WIDTH)
        low = np.maximum(start - radius*WIDTH - 1, 0)
        tags[(tags == m-1) & (ell[low] >= 2**m)] = m

    nodes, merged = {}, {}
    for m in reversed(range(LEVELS)):
        h = 2**m
        size = SIDE//h + 5
        p = np.indices((size,)*3).reshape(3, -1).T
        p = p[p.sum(1) % 2 == 0]
        x = (p-2)*h + EX*(h-1)
        r = h / ell[np.clip(x[:, axis], 0, SIDE)]
        w = np.sqrt(np.clip(np.where(r <= 1, 4*r*r-1, 4-r*r)/3, 0, 1))
        a = np.zeros((size,)*3)
        a[tuple(p.T)] = w * rng.standard_normal(len(w))
        nodes[m] = a.copy()
        if m+1 < LEVELS:
            parent = merged[m+1]
            source = np.argwhere(parent != 0)
            for offset, count in zip(*MASK):
                dest = 2*(source-2) + offset + 2
                keep = ((dest >= 0) & (dest < size)).all(axis=1)
                a[tuple(dest[keep].T)] += (count/8) * parent[tuple(source[keep].T)]
        # Only the prefix of tiles through the last one requiring level m
        # can read this level. Retain its M6 halo, rounded to whole 4^3 pages.
        end = start[tags <= m][-1] + WIDTH
        hi = (end - EX[axis]*(h-1))//h + 4
        a.swapaxes(0, axis)[4*(hi//4+1):] = 0
        merged[m] = a
    return tags, nodes, merged


def limit(field, points, m, direction):
    # Select the polynomial just inside the tile, then evaluate its analytic
    # value and three derivatives exactly on the common face.
    h = 2**m
    q = (points - EX*(h-1)) / h
    side = q + direction / (4096*h)
    base = np.floor(side).astype(int)
    odd = base.sum(1, keepdims=True) % 2
    base += odd
    sign = 1 - 2*odd
    planes = ((side-base)*sign @ NORMALS.T - 1) * [-1, 1, 1, 1]
    region = np.argmax(np.column_stack((np.zeros(len(q)), planes)), axis=1)
    offsets, matrices = tables()
    p = base[:, None] + sign[:, None]*offsets[region] + 2
    coeff = np.einsum('nij,nj->ni', matrices[region], field[tuple(p.transpose(2, 0, 1))])
    u = (q - base)*sign
    deriv = [EXP[:, i] * np.prod(u[:, None]**np.maximum(EXP-e, 0), axis=-1)
             for i, e in enumerate(np.eye(3, dtype=int))]
    grad = np.einsum('ni,dni->nd', coeff, deriv)*sign/(h*PITCH)
    return np.column_stack(((coeff*monomial(u)).sum(1), grad))


def main():
    rng = np.random.default_rng(20261228)
    jumps, errors = [], []
    x = np.arange(SIDE+1)
    for axis in range(3):
        for ell in (np.exp2(np.clip((x-3)/4, 0, 3)), np.where(x < 7, 1., 8.)):
            tags, nodes, merged = build(rng, axis, ell)
            for i in np.flatnonzero(np.diff(tags)):
                p = rng.integers(0, 16*SIDE+1, (32, 3))/16
                p[:8] = np.indices((2, 2, 2)).reshape(3, -1).T*SIDE
                p[:, axis] = (i+1)*WIDTH
                normal = np.eye(3)[axis]
                a = limit(merged[tags[i]], p, tags[i], -normal)
                b = limit(merged[tags[i+1]], p, tags[i+1], normal)
                # Reference: sum every unrefined level via the M6 volume formula.
                ref = np.zeros_like(a)
                for m, field in nodes.items():
                    indices, jet = stencil(p, m)
                    ref += np.einsum('ni,nik->nk', field[tuple(indices.transpose(2, 0, 1))], jet)
                jumps.append(a-b)
                errors.extend((a-ref, b-ref))
    print(f'{len(jumps)} transitions, {len(np.vstack(jumps))} probes')
    for name, samples in [('seam', jumps), ('reference', errors)]:
        err = np.abs(np.vstack(samples))
        print(f'{name}: max value {err[:, 0].max():.3g}, gradient component {err[:, 1:].max():.3g}')
        np.testing.assert_allclose(err, 0, atol=1e-10, rtol=0)


if __name__ == '__main__':
    main()
