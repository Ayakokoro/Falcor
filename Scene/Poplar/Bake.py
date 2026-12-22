"""Build trilinear JGP1 volumes from geometric pore survival measured on a binary CT.

Locations in arrays are ZYX. Lengths and precision diagonals are XYZ.
Resolution means the number of cells, so a level with n cells has n+1 nodes.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from JointGPIS import write_grid
sys.path.pop(0)

LAGS = np.array([1, 2, 4, 8, 16, 32, 64])
ALBEDO = np.array([.65, .46, .26])
TABLE = HERE / 'Survival.npz'


def prepare_table(path):
    """Extract only the two required normalized survival functions."""
    with np.load(path) as lut:
        rows = [np.flatnonzero((lut['specs'] == pair).all(axis=1)).item()
                for pair in [(1, 0.), (16, .5)]]
        np.savez_compressed(TABLE, u=lut['u'], r=lut['lags_in_ell'],
                            curves=lut['survival'][rows], seed=lut['seed'], knots=lut['knots'])


def reduce5(a):
    # Sum after the ray test, never before. Each 5^3 block count fits in uint8.
    n = len(a) // 5
    return a.reshape(n, 5, n, 5, n, 5).sum(axis=(1, 3, 5), dtype=np.uint8)


def weights(cells, bins):
    dist = np.arange(cells + 1)[:, None] - (np.arange(bins) + .5) * cells / bins
    return np.maximum(1. - np.abs(dist), 0.).astype('f')


def project(counts, w):
    volume = counts.astype('f', copy=False)
    for _ in range(3):
        volume = np.moveaxis(w @ volume.reshape(len(volume), -1), 0, -1).reshape(
            *volume.shape[1:], len(w))
    return volume


def observations(void, levels):
    # Aggregate conditional probabilities around each grid node, in both
    # signs of each axis. Exclude rays which would extend outside the scan.
    bins = reduce5(void)
    w = {n: weights(n, len(bins)) for n in levels}
    pore = {n: project(bins, w[n]) / (125 * np.einsum('i,j,k->ijk', *([w[n].sum(1)] * 3)))
            for n in levels}
    stats = {n: np.zeros((3, len(LAGS), 2, n+1, n+1, n+1), 'f') for n in levels}
    for axis in range(3):
        free = void.copy()
        for l, d in enumerate(LAGS):
            # At d>=2 concatenate two free intervals of length d/2.
            a = [slice(None)] * 3
            b = a.copy()
            delta = max(d // 2, 1)
            a[2-axis] = slice(None, -d)
            b[2-axis] = slice(delta, len(void)-d+delta)
            free[tuple(a)] &= free[tuple(b)]
            c = a.copy()
            c[2-axis] = slice(d, None)
            scratch = np.zeros_like(free)
            for start in (tuple(a), tuple(c)):
                for j, values in enumerate((free[tuple(a)], void[start])):
                    scratch[start] = values
                    counts = reduce5(scratch)
                    for n in levels:
                        stats[n][axis, l, j] += project(counts, w[n])
                scratch.fill(False)
        print('Measured free intervals along', 'XYZ'[axis], flush=True)
    return pore, stats


def predict(kind, u, ell, lags, lut):
    """Stationary prior. ell is [nodes or 1, trial lengths or 1] in CT voxels."""
    r = lags[None, None, :] / ell[:, :, None]
    if kind == 'macro':
        # chi = phi(u)/(sqrt(2 pi) Phi(u) ell), valid for constant u.
        rate = np.exp(-.5*u*u)/(2*np.pi*ndtr(u))
        return np.exp(-rate[:, None, None]*r)
    grid, times, tables = lut
    j = np.clip(np.searchsorted(grid, u)-1, 0, len(grid)-2)
    f = ((u-grid[j]) / (grid[j+1]-grid[j]))[:, None, None]
    t = np.minimum(r, times[-1]) / times[1]
    k = np.minimum(t.astype(int), len(times)-2)
    g = t-k
    row = tables[int(kind == 'dual')]
    def sample(i):
        return (1-g)*row[i[:, None, None], k] + g*row[i[:, None, None], k+1]
    return (1-f)*sample(j)+f*sample(j+1)


def lengths(kind, p, counts, lut, fine_res):
    # Estimate global axis lengths on this scan as anchors for low-count
    # neighborhoods. The local fit only uses lengths up to one rounded cell.
    cells = len(p)-1
    keep = LAGS <= np.ceil(fine_res/cells*1.05)
    d = LAGS[keep]
    u = ndtri(np.clip(p.ravel().astype(float), .07, .995))
    allcounts = counts.reshape(3, len(LAGS), 2, -1).astype(float)
    overall = allcounts.sum(axis=3)
    target = overall[:, :, 0] / overall[:, :, 1]
    total_void = allcounts[0, 0, 1].sum() / (2*(fine_res-1)*fine_res**2)
    trials = np.geomspace(.5, 1024, 600)
    global_pred = predict(kind, ndtri(np.array([total_void])), trials[None, :], LAGS, lut)[0]
    anchor = trials[np.argmin(((target[:, None, :]-global_pred)**2).mean(axis=2), axis=1)]
    ell = np.empty((len(u), 3))
    error = []
    for axis, base in enumerate(anchor):
        # Prevent extreme local support bounds when every measured ray escapes.
        values = base*np.geomspace(.5, 2., 49)
        good, valid = allcounts[axis, keep].transpose(1, 2, 0)
        confidence = np.minimum(1., valid/(.12*(fine_res/cells)**3))
        y = good/np.maximum(valid, 1.e-10)
        regularizer = .0004*np.log(values/base)**2
        err = 0.
        for start in range(0, len(u), 1024):
            ix = slice(start, start+1024)
            predicted = predict(kind, u[ix], values[None, :], d, lut)
            loss = np.mean(confidence[ix, None, :]*(predicted-y[ix, None, :])**2, axis=2)
            best = (loss+regularizer).argmin(axis=1)
            ell[ix, axis] = values[best]
            err += loss[np.arange(len(best)), best].sum()
        error.append(np.sqrt(err/len(u)))
    return u, ell, dict(lengths_ct_xyz=anchor.tolist(), training_lags=d.tolist(),
                        weighted_local_fit_rms=error, fraction_at_bounds=float(np.mean(
                            (ell <= .50001*anchor) | (ell >= 1.99999*anchor))))


def bake(output, n, kind, p, counts, lut, fine_res):
    u, ell, info = lengths(kind, p, counts, lut, fine_res)
    ratio = 16. if kind == 'dual' else 1.
    params = np.zeros((len(u), 14), np.float32)
    params[:, 0] = 1. / fine_res
    params[:, 1] = np.pi/4 if kind == 'dual' else 0.
    params[:, 2:5] = (fine_res/ell)**2
    params[:, 8:11] = params[:, 2:5]/(ratio*ratio)
    rgb = np.zeros((len(u), 36), np.float32)
    rgb[:, :3] = ALBEDO
    rgb[:, 3:6] = np.log(ALBEDO/(1.-ALBEDO))
    grid = write_grid(output/f'{kind}-{n}.gpis', [-.5]*3, 1./n,
                      u.reshape(p.shape)/fine_res, (np.arange(len(u)), params, rgb))
    print(kind, n, 'anchor in CT voxels', np.round(info['lengths_ct_xyz'], 2),
          'bytes', grid['bytes'], flush=True)
    return dict(**grid, **info, long_share=.5 if kind == 'dual' else 0., length_ratio=ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--levels', nargs='+', type=int, default=[32, 16, 8])
    parser.add_argument('--output', type=Path, default=HERE)
    parser.add_argument('--extract-lut', type=Path, help='Recreate Survival.npz from a TwoScaleSurvival.py train file.')
    args = parser.parse_args()
    if not all(4 <= n <= 64 for n in args.levels):
        parser.error('Expected 4 to 64 cells per axis.')
    if args.extract_lut:
        prepare_table(args.extract_lut)
    with np.load(TABLE) as data:
        lut = data['u'], data['r'], data['curves']
    with np.load(HERE/'Poplar-500.npz') as scan:
        void = ~scan['solid']
    if void.dtype != np.bool_ or void.shape != (500, 500, 500):
        raise ValueError('Expected a 500^3 binary Poplar scan.')
    p, stats = observations(void, args.levels)
    report = {}
    for n in args.levels:
        for kind in ('macro', 'single', 'dual'):
            report[f'{kind}-{n}'] = bake(args.output, n, kind, p[n], stats[n], lut, len(void))
    (args.output/'Bake.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
