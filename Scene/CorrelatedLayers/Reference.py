"""Independent full-ray GP references. No lattice, no intersections between renderer samples.

Work in units of ell_min with unit field variance. IID normal draws from a dense
covariance factor give a sampled-path survival upper estimate. Expected counts
of unobserved crossings bound the gap to continuous-path survival. The bounds
apply to the specified continuous process, not the finite MC estimate.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import math
import numpy as np
from scipy.special import ndtr, log_ndtr

from Fields import OUT, BASE, COUNT, GAP, HEIGHT, RATIOS, WIDTH, SUB


def phi(x):
    return math.exp(-.5*x*x)/math.sqrt(2*math.pi)


def reverse_rate(beta):
    # Expected number of crossings in the direction opposite the mean,
    # divided by the difference in endpoint void probabilities.
    return max(0., phi(beta)/beta-ndtr(-beta))


def draws(K, count, rng):
    eig, U = np.linalg.eigh(K)
    keep = eig > 2.e-14
    B = (U[:, keep]*np.sqrt(eig[keep])).T.copy()
    if np.max(np.abs(B.T @ B-K)) > 2.e-12:
        raise ValueError("Dense GP factorization lost accuracy")
    for first in range(0, count, 8192):
        n = min(count-first, 8192)
        yield rng.standard_normal((n, len(B))) @ B


def stack(count, rng):
    for q in GAP:
        # No assumptions on the correlations of distinct valleys.
        index = np.arange(COUNT)
        K = np.exp(-.5*(q*(index[:, None]-index))**2)
        passed = np.zeros((len(BASE), COUNT), dtype=np.int64)
        for batch in draws(K, count, rng):
            minima = np.minimum.accumulate(batch, axis=1)
            for row, a in zip(passed, BASE):
                row += (minima > -a).sum(axis=0)
        for a, row in zip(BASE, passed):
            # A miss with every valley centre positive must contain a
            # wrong-way crossing on one of the adjacent linear ramps.
            beta = 2*(HEIGHT-a)/q
            bound = (index+1)*2*reverse_rate(beta)*(ndtr(HEIGHT)-ndtr(a))
            logT = (index+1)*(1+2*reverse_rate(beta))*(log_ndtr(a)-log_ndtr(HEIGHT))
            T = row / count
            if abs(T[0]-ndtr(a)) > 5/math.sqrt(4*count):
                raise ValueError("One layer must agree with the normal CDF")
            if a == 0.:
                exact = .25+math.asin(K[0, 1])/(2*math.pi)
                if abs(T[1]-exact) > 5/math.sqrt(4*count):
                    raise ValueError("Two layers disagree with the arcsine law")
            yield dict(kind="stack", a=a, q=q, samples=count, T=T.tolist(), grid_bound=bound.tolist(),
                       macro=np.exp(logT).tolist())


def scale(count, rng, intervals, sub):
    for length in WIDTH:
        for ratio in RATIOS:
            # Uniform in integral dt/ell. The positive ramps are accounted for analytically.
            b = (ratio-1)/length
            u = np.linspace(0., 1., intervals+1)
            width = np.exp(math.log(ratio)*u)
            t = length*u if ratio == 1 else (width-1)/b
            integral = length if ratio == 1 else math.log(ratio)/b
            mean_tau = math.log(2.)+log_ndtr(HEIGHT)
            lost_bound = 0.
            for ell in (1., ratio):
                reverse = reverse_rate(HEIGHT * ell * sub/length)
                mean_tau += reverse*(math.log(2.)+log_ndtr(HEIGHT))
                lost_bound += reverse*(ndtr(HEIGHT)-.5)
            row = dict(kind="scale", a=length, q=ratio, samples=count, intervals=intervals,
                       macro=math.exp(-mean_tau-integral/math.pi))
            for dim in (1, 3):
                # Normalized Gaussian basis in D dimensions, restricted to an axial ray.
                ss = width[:, None]**2 + width**2
                K = ((2*width[:, None]*width/ss)**(.5*dim)) * np.exp(-(t[:, None]-t)**2/ss)
                expected_down = math.sqrt(1.+.5*dim*b*b)*integral/(2*math.pi)
                discrete = np.arccos(np.clip(K.diagonal(1), -1., 1.)).sum()/(2*math.pi)
                # At zero threshold each detected positive-to-negative pair
                # accounts for at least one downcrossing. No independence assumption.
                bound = lost_bound + expected_down-discrete
                if bound < -1.e-10:
                    raise ValueError("Negative missed-crossing bound")
                if dim == 3 and ratio == 1:
                    row["d3"] = row["d1"].copy()
                    continue
                fine, coarse = 0, 0
                for batch in draws(K, count, rng):
                    fine += (batch.min(axis=1) > 0).sum()
                    coarse += (batch[:, ::2].min(axis=1) > 0).sum()
                row[f"d{dim}"] = dict(T=float(fine/count), coarse=float(coarse/count), grid_bound=max(0., bound),
                                      corrected_macro=math.exp(-mean_tau-2*expected_down))
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=2097152)
    p.add_argument("--intervals", type=int, default=128)
    p.add_argument("--seed", type=int, default=7123456)
    args = p.parse_args()
    if args.samples < 1 or args.intervals < 2 or args.intervals % 2:
        p.error("Use positive samples and an even number of intervals")
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(exist_ok=True, parents=True)
    data = list(stack(args.samples, rng))
    for row in scale(args.samples, rng, args.intervals, SUB):
        data.append(row)
        print(row["a"], row["q"], "T1D", row["d1"]["T"], "T3D", row["d3"]["T"], "macro", row["macro"], flush=True)
    (OUT/"reference.json").write_text(json.dumps(dict(seed=args.seed, data=data), indent=2, allow_nan=False), encoding="utf8")
