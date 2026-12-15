"""Build two orientation targets per active Bay Cedar node from training hits only.

xyz is in XYZ grid coordinates, axes are unit vectors with spatially coherent signs.
Moments are packed xx yy zz xy xz yz, without a prior or empty-group fill.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

from InitMixture import ROOT, principal, projector, splats, training_hits


def statistics(axes, normals, chunks):
    # Group at each destination corner, not just at the nearest grid point.
    size = 2*len(axes)
    mass = np.zeros(size)
    sq_mass = np.zeros(size)
    sums = np.zeros((6, size))
    nn = projector(normals)
    for nodes, hits, w in chunks:
        score = np.abs(np.einsum('ijk,ik->ij', axes[nodes], normals[hits]))
        group = 2*nodes + (score[:, 1] > score[:, 0])
        w = w.astype(np.float64)
        mass += np.bincount(group, w, minlength=size)
        sq_mass += np.bincount(group, w*w, minlength=size)
        for k in range(6):
            sums[k] += np.bincount(group, w*nn[hits, k], minlength=size)
    np.divide(sums, mass, out=sums, where=mass > 0)
    neff = np.divide(mass**2, sq_mass, out=np.zeros_like(mass), where=sq_mass > 0)
    return (sums.T.reshape(-1, 2, 6).astype('<f4'), mass.reshape(-1, 2).astype('<f4'),
            neff.reshape(-1, 2).astype('<f4'))


def orient(axes, lookup):
    edges = []
    for dim in range(3):
        v = np.moveaxis(lookup, dim, 0)
        a, b = v[:-1], v[1:]
        keep = (a >= 0) & (b >= 0)
        edges.append((a[keep], b[keep]))
    i, j = (np.concatenate(side) for side in zip(*edges))
    n = len(axes)
    parity = sum(np.nonzero(lookup >= 0)) % 2
    rows = np.r_[i, np.full(n, n, np.int32)]
    cols = np.r_[j, np.arange(n, dtype=np.int32)]
    for label in range(2):
        v = axes[:, label]
        # Weak global orientation from the unsigned axes, independent of hit ray directions.
        anchor = np.linalg.eigh(v.T @ v)[1][:, -1]
        if anchor[np.argmax(np.abs(anchor))] < 0.:
            anchor *= -1
        ref = v @ anchor
        dot = np.einsum('ij,ij->i', v[i], v[j])

        # A maximum-alignment spanning tree propagates signs along reliable edges.
        # A virtual root orients disconnected components with weak anchor links.
        costs = -np.r_[np.abs(dot), .01*np.abs(ref) + 1.e-7]
        tree = minimum_spanning_tree(csr_matrix((costs, (rows, cols)), shape=(n+1, n+1)))
        _, parent = breadth_first_order(tree, n, directed=False)
        parent[n] = n
        if np.any(parent < 0):
            raise RuntimeError('Orientation tree missed active nodes')
        vectors = np.vstack((v, anchor))
        sign = np.where((vectors*vectors[parent]).sum(1) < 0., -1., 1.)
        while (parent != n).any():
            sign *= sign[parent]
            parent = parent[parent]
        sign = sign[:n]

        # Red-black updates use all six neighbors and never exchange component labels.
        graph = csr_matrix((dot, (i, j)), shape=(n, n))
        graph = graph + graph.T
        for _ in range(8):
            flips = 0
            for side in (0, 1):
                vote = graph @ sign + .01*ref
                change = (parity == side) & (sign*vote < 0.)
                sign[change] *= -1.
                flips += change.sum()
            if not flips:
                break
        signed = dot*sign[i]*sign[j]
        print(f'Axis {label} negative neighbor dots {(dot < 0).mean():.4%} -> '
              f'{(signed < 0).mean():.4%}, mean dot {signed.mean():.5f}', flush=True)
        v *= sign[:, None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT/'visibility-fit-196')
    parser.add_argument('--data', type=Path, default=ROOT/'joint-normal-196')
    parser.add_argument('--initial', type=Path, default=ROOT/'mixture-196/init/initial.npy')
    parser.add_argument('--out', type=Path, default=ROOT/'separation-196/targets.npz')
    args = parser.parse_args()
    start = perf_counter()
    mask, xyz, normals = training_hits(args.base, args.data)
    initial = np.load(args.initial)
    if initial.shape != (mask.sum(), 2, 6) or not np.allclose((normals**2).sum(1), 1., atol=.001):
        raise ValueError('Unexpected initial tensors or training normals')
    print(f'{len(normals)} training hits, {mask.sum()} active nodes, {perf_counter()-start:.2f}s', flush=True)
    axes = np.ascontiguousarray(principal(initial), dtype='<f4')
    lookup, chunks = splats(mask, xyz)
    moments, weight, neff = statistics(axes, normals, chunks)
    del chunks
    print(f'Observed groups {(weight > 0).sum(0)}, both {(weight > 0).all(1).sum()}, '
          f'both neff >= 2 {(neff >= 2).all(1).sum()}, {perf_counter()-start:.2f}s', flush=True)
    orient(axes, lookup)
    result = dict(axes=axes, moments=moments, weight=weight, neff=neff, xyz=xyz, normals=normals)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('Non-finite separation targets')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **result)
    print(f'{args.out} in {perf_counter()-start:.2f}s', flush=True)


if __name__ == '__main__':
    main()
