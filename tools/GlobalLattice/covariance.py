"""Fit an FCC M6 noise stencil, then validate its exact covariance on new pairs.

Run with python -B tools/GlobalLattice/covariance.py from the Falcor checkout.
All calculations use independent, unit variance coefficients. Distances during
training are in grid units, while held-out distances are in target SE lengths.
"""
import json
from pathlib import Path

import numpy as np

from basis import NORMALS, lattice, weights


OUT = Path(__file__).resolve().parents[2] / 'build/GlobalLattice/covariance.json'
TRAIN_SEED, TEST_SEED = 113, 9341


def covariance_terms(first, second):
    """Coefficients of 1, b and b² in the unnormalized covariance of two points."""
    i, v = first
    j, w = second
    # A pair of stencils overlaps at the two centers if they are neighbors.
    # The twelve-neighbor sets have 12,4,4,2,1 shared sites at d²=0,2,4,6,8.
    d = i[:, :, None, :].astype(np.int32) - j[:, None, :, :].astype(np.int32)
    r2 = np.einsum('...i,...i->...', d, d)
    common = np.array([12, 0, 4, 0, 4, 0, 2, 0, 1, 0])
    vw = v[:, :, None] * w[:, None, :]
    return np.column_stack([(vw * m).sum((1, 2)) for m in
                            (r2 == 0, 2 * (r2 == 2), common[np.minimum(9, r2)])])


def phase_average(covariance=covariance_terms):
    """Integrate degree-six variance on the two FCC tetrahedra by Duffy mapping."""
    nodes, quadrature = np.polynomial.legendre.leggauss(5)
    a, b, c = np.indices((5, 5, 5)).reshape(3, -1)
    u, v, t = (nodes[[a, b, c]] + 1) / 2
    mass = quadrature[a] * quadrature[b] * quadrature[c] * (1-u)**2 * (1-v) / 8
    xyz = np.stack((u, (1-u)*v, (1-u)*(1-v)*t), axis=1)
    # Four corner tetrahedra and one central tetrahedron of double volume.
    total = 0.
    for points, multiplicity in [(xyz, 4), (xyz + 1 - xyz.sum(1, keepdims=True), 2)]:
        vtx = weights(points)
        total += multiplicity * (mass @ covariance(vtx, vtx))
    return total


def directions(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def fit(avg):
    rng = np.random.default_rng(TRAIN_SEED)
    x = rng.random((512, 3))
    u, wx = directions(rng, len(x)), weights(x)
    distances = np.array([0., .4, .8, 1.2, 1.6, 2., 2.4, 3., 4.])
    terms = np.stack([covariance_terms(wx, weights(x + d*u)) for d in distances])
    # Evaluate uniformly weighted MSE over all training pairs on a 0.01 grid.
    b = np.arange(151) / 100
    h = np.arange(30, 146) / 100
    poly = np.stack((np.ones_like(b), b, b*b))
    predicted = (terms @ poly) / (avg @ poly)
    target = np.exp(-.5 * (distances[:, None] * h)**2)
    mse = (predicted**2).mean((0, 1))[:, None] + (target**2).mean(0)[None, :]
    mse -= (2 / len(distances)) * predicted.mean(1).T @ target
    i, j = np.unravel_index(mse.argmin(), mse.shape)
    return dict(raw=(0., h[mse[0].argmin()]), filtered=(b[i], h[j]))


def gradient_check(x, wx, covariance, h):
    """Local analytic noise-gradient covariance for phases in the first cube."""
    # The centered four-point derivative is exact on cubics. Stay strictly
    # inside each tetrahedron so all four calls index the same coefficients.
    margins = np.column_stack([x, 1-x, np.abs(x @ NORMALS.T - 1)])
    dt = margins.min(1, keepdims=True) / 3
    assert np.all(dt > 0)
    deriv = []
    for axis in np.eye(3):
        w = np.zeros_like(wx[1])
        for offset, factor in [(-2, 1), (-1, -8), (1, 8), (2, -1)]:
            i, z = weights(x + dt * offset * axis)
            assert np.array_equal(i, wx[0])
            w += factor*z
        deriv.append((wx[0], w / (12*dt*h)))
    cov = np.array([[covariance(a, b) for a in deriv] for b in deriv])
    # Compare with the 3x3 identity, the SE target in units of sigma²/ell².
    err = cov - np.eye(3)[:, :, None]
    return dict(mean_matrix=cov.mean(2).tolist(), phase_std_matrix=cov.std(2).tolist(),
                relative_frobenius_rms=np.sqrt(np.mean((err*err).sum((0, 1)))/3))


def validate(covariance, h):
    rng = np.random.default_rng(TEST_SEED)
    x = rng.random((1024, 3))
    wx = weights(x)
    v = covariance(wx, wx)
    ref = weights(np.array([[0., 0., 0.], [1., 1., 1.]]))
    info = dict(h_over_ell=h, nearest_neighbor_over_ell=h*np.sqrt(2), phase_std=v.std(), phase_min=v.min(),
                phase_max=v.max(), phase_mean=v.mean(),
                gradient_covariance=gradient_check(x, wx, covariance, h),
                variance_at_000_and_111=covariance(ref, ref).tolist())
    errors, metrics = [], {}
    for label, direction in [('sphere', directions(rng, len(x))), ('100', np.array([1., 0., 0.])),
                             ('110', np.array([1., 1., 0.])/np.sqrt(2)), ('111', np.ones(3)/np.sqrt(3))]:
        rows = []
        for r in (0., .25, .5, 1., 1.5, 2., 3., 4.):
            y = x + direction * (r/h)
            k = covariance(wx, weights(y))
            target = np.exp(-.5*r*r)
            err = k - target
            rows.append(dict(r_over_ell=r, mean_k=k.mean(), target=target,
                             rmse=np.sqrt(np.mean(err**2)), max_abs=np.abs(err).max()))
            if label == 'sphere':
                errors.append(err)
        metrics[label] = rows
    info.update(sphere_rmse=np.sqrt(np.mean(np.square(errors))), by_direction=metrics)
    return info


def gaussian_fir(h, radius):
    """Offline accuracy comparison. The box adds variance h^2/3 per axis
    to the smoothing kernel. Subtract it from the target variance 1/2.
    The finite spherical cutoff changes this moment slightly.
    """
    radius_grid = int(np.ceil(radius/h))
    j = lattice(radius_grid)
    j = j[(j*j).sum(1)*h*h <= radius**2 + 1.e-12]
    w = np.exp(-(j*j).sum(1)*h*h / (1.-2.*h*h/3.))
    # Zero-padded autocorrelation of the small filter, not of a realization.
    n = radius_grid*4+1
    taps = np.zeros((n,n,n))
    taps[tuple(j.T)] = w
    ac = np.fft.ifftn(np.abs(np.fft.fftn(taps))**2).real
    def cov(first, second):
        i, v = first
        k, z = second
        diff = i[:, :, None, :] - k[:, None, :, :]
        valid = np.max(np.abs(diff), axis=-1) <= radius_grid*2
        table = ac[tuple(np.moveaxis(diff % n,-1,0))]
        return np.einsum('ni,nj,nij->n', v, z, table*valid)
    # Integrate the local variance with the same phase quadrature as above.
    amp = 1/np.sqrt(phase_average(cov))
    ac *= amp*amp
    # Check a subset by explicit coefficient expansion without FFT.
    def expand(x):
        i, v = weights(np.array([x]))
        p, inv = np.unique((i[0,:,None,:]+j[None,:,:]).reshape(-1,3), axis=0, return_inverse=True)
        return dict(zip(map(tuple,p), np.bincount(inv.reshape(-1), (amp*v[0,:,None]*w).ravel())))
    x = np.array([.2,.3,.4])
    y = np.array([1.6,-.7,1.1])
    ex, ey = expand(x), expand(y)
    assert abs(sum(v*ey.get(k,0.) for k,v in ex.items()) - cov(weights(x[None,:]),weights(y[None,:]))[0]) < 1e-12
    return dict(taps=len(j), A=amp, cutoff_over_ell=radius, **validate(cov, h))


if __name__ == '__main__':
    avg = phase_average()
    # The phase mean before normalization is (29 + 183 b + 774 b²)/140.
    assert np.max(np.abs(avg - np.array([29, 183, 774])/140)) < 1e-12
    result = dict(training_seed=TRAIN_SEED, test_seed=TEST_SEED, train_pairs_per_radius=512,
                  test_pairs_per_radius_direction=1024, phase_integrated_terms=avg.tolist(),
                  metric='unit variance SE covariance RMSE, including distance zero')
    for name, (b, h) in fit(avg).items():
        print(name, b, h, 1/np.sqrt(avg @ [1., b, b*b]), flush=True)
        p = np.array([1., b, b*b])
        A = 1/np.sqrt(avg @ p)
        result[name] = dict(b=b, A=A, **validate(lambda a,c: covariance_terms(a,c) @ p * A**2, h))
        print({k:v for k,v in result[name].items() if not isinstance(v, dict)}, flush=True)
    result['offline_fir'] = [gaussian_fir(.5/np.sqrt(2), r) for r in (1.5,2.,2.5)]
    for cfg in result['offline_fir']:
        print('offline',cfg['taps'], cfg['sphere_rmse'], cfg['gradient_covariance']['relative_frobenius_rms'])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
