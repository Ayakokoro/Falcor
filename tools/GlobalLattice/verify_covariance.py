"""Check dyadic FCC covariance on the analytic 4d..16d Iris profile.

This uses the exact inner product of the discrete white-noise weights,
not an estimate from renders. The ideal comparison is isotropic nonstationary
SE with unit variance. Float texture interpolation and RNG error are excluded.
"""
import json

import numpy as np
from basis import weights
from verify_gpu import ROOT, stencil_taps


D = 4. / 140.
ORIGIN = np.array([-146/140, 1-146/140, -8*D])
SIZE = np.array([292/140, 292/140, 16*D])
X = np.arange(-146, 147) / 140.
U = np.clip((X + .6)/1.2, 0., 1.)
LENGTH = (4*D*np.exp2(2*U*U*(3-2*U))).astype('f4').astype(float)


def ell(x):
    return np.interp(x, X, LENGTH)


def check(compact):
    taps, step = stencil_taps(compact)
    # Autocorrelation of the node filter, padded to avoid cyclic overlap.
    offsets = taps[:, :3].astype(int)
    diameter = 2 * abs(offsets).max()
    fir = np.zeros((2*diameter+1,)*3)
    fir[tuple(offsets.T)] = taps[:, 3]
    ac = np.fft.ifftn(abs(np.fft.fftn(fir))**2).real
    base = LENGTH[0] * step

    def layer(x, m):
        length = LENGTH[0] * 2**m
        pitch = base * 2**m
        origin = ORIGIN + [pitch-base, 0, 0]
        i, w = weights((x-origin) / pitch)
        r = length / ell(origin[0] + i[..., 0]*pitch)
        fraction = np.where(r < 1, 4*r*r - 1, 4-r*r) / 3.
        return i, w * np.sqrt(np.clip(fraction, 0., 1.))

    def covariance(x, y):
        result = np.zeros(len(x))
        for m in range(3):
            i, v = layer(x, m)
            j, w = layer(y, m)
            d = i[:, :, None] - j[:, None, :]
            valid = (abs(d) <= diameter).all(axis=-1)
            c = ac[tuple(np.moveaxis(d % len(ac), -1, 0))]
            result += np.einsum('ni,nj,nij->n', v, w, c*valid)
        return result

    # Stratify separations by the length at the first point. Keep both
    # points inside the object box even for the longest separations.
    rng = np.random.default_rng(727)
    results = []
    for distance in (0., .25, .5, 1., 1.5, 2.):
        x = ORIGIN + rng.random((65536, 3)) * SIZE
        u = rng.standard_normal(x.shape)
        y = x + distance * ell(x[:, 0])[:, None] * u / np.linalg.norm(u, axis=1)[:, None]
        inside = ((y >= ORIGIN) & (y <= ORIGIN+SIZE)).all(axis=1)
        x, y = x[inside][:1024], y[inside][:1024]
        assert len(x) == 1024
        lx, ly = ell(x[:, 0]), ell(y[:, 0])
        s = lx*lx + ly*ly
        expected = (2*lx*ly/s)**1.5 * np.exp(-np.sum((x-y)**2, axis=1)/s)
        actual = covariance(x, y)
        error = actual - expected
        results.append(dict(distance_over_ell=distance, mean=float(actual.mean()),
                            target=float(expected.mean()), rmse=float(np.mean(error**2)**.5),
                            max_abs=float(abs(error).max())))
    return dict(pairs_per_distance=1024, taps=len(taps), rows=results,
                rmse=float(np.mean([r['rmse']**2 for r in results])**.5))


if __name__ == '__main__':
    output = ROOT / 'build/FCC/Multilevel/covariance.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {name: check(name == 'compact') for name in ['gaussian', 'compact']}
    output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    for name, row in data.items():
        print(name, 'RMSE', row['rmse'], 'mean variance', row['rows'][0]['mean'])
    print(output)
