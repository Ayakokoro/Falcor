"""Rao-Blackwellize one source direction on the existing cubic Lattice.

An exploratory transmittance estimator for one camera flight. This changes
neither the source spacing nor the ray polynomial. It does not return a hit.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import math

import numpy as np
from scipy.special import ndtr

from Fields import COUNT, GAP, HEIGHT, OUT


def coefficients(q, a, n):
    # Knot and mean-face breakpoints, all lengths measured in units of ell.
    d = .5
    faces = np.arange(2*n+1)*(.5*q)
    s = np.union1d(faces, np.arange(0., faces[-1], d))
    mean = np.interp(s, faces, [HEIGHT, a]*n+[HEIGHT])
    taps = d*np.arange(-6, math.ceil(s[-1]/d)+7)
    x = s[:, None]-taps
    v = np.clip((3.-abs(x))*2., 0., 1.)
    g = (.893243842*math.sqrt(d))*np.exp(-x*x)
    W = g*v*v*(3.-2*v)
    Wt = -2*x*W - 12.*g*np.sign(x)*v*(1.-v)
    # Extract the unit coefficient direction with a strong influence on
    # every trough. Other projections give the same mean if positive.
    b = W[np.searchsorted(s, faces[1::2])].sum(axis=0)
    b /= np.linalg.norm(b)
    h = np.diff(s)[:, None]
    weights = np.stack((W[:-1], W[:-1]+h*Wt[:-1]/3., W[1:]-h*Wt[1:]/3., W[1:]),axis=1)
    A = weights @ b
    if np.min(A) <= 0:
        raise ValueError("This experiment requires a strictly positive mode on the ray")
    intercept = mean[:-1,None] + np.diff(mean)[:,None]*(np.arange(4)/3)
    return A, weights, intercept, b


def split(curves):
    """Bernstein coefficients of both halves of each cubic."""
    l, j, k, r = curves.T
    ab, bc, cd = .5*(l+j), .5*(j+k), .5*(k+r)
    b0,b1 = .5*(ab+bc), .5*(bc+cd)
    m = .5*(b0+b1)
    return np.stack([l,ab,b0,m,m,b1,cd,r],axis=1).reshape(-1,4)


def integrate(B, A, tol):
    # For positive A, B(t)/A(t) is a convex combination of B_i/A_i
    # within each piece. Endpoints give the other side of the enclosure.
    ratios = B/A
    lower = ratios.min(axis=(1,2))
    upper = np.minimum(ratios[:,:,0].min(axis=1),ratios[:,-1,3])
    rows, pieces = np.nonzero(ratios.min(axis=2) < upper[:,None]-tol)
    refinements = len(rows)
    if len(rows):
        a, b = A[pieces], B[rows,pieces]
        for _ in range(40):
            a,b = split(a),split(b)
            rows = np.repeat(rows,2)
            child = b/a
            np.minimum.at(upper,rows,child[:,0])
            keep = child.min(axis=1)<upper[rows]-tol
            if not keep.any():
                break
            rows,a,b = rows[keep],a[keep],b[keep]
        else:
            raise ArithmeticError("Conditional interval did not converge")
    lower = np.maximum(lower,upper-tol)
    return ndtr(.5*(lower+upper)), lower, upper, refinements


def clear(curves):
    """Independent binary check using the derivative roots of every cubic."""
    l, j, k, r = curves.transpose(2,0,1)
    m = np.minimum(l,r).min(axis=1)
    rows, intervals = np.nonzero((np.minimum(j,k)<0) & (m>=0)[:,None])
    if len(rows):
        a,b,c,d=curves[rows,intervals].T
        p3,p2,p1=d-3*c+3*b-a,3*(a-2*b+c),3*(b-a)
        roots = np.sqrt(np.maximum(0.,p2*p2-3*p3*p1))
        for sign in (-1.,1.):
            with np.errstate(divide="ignore",invalid="ignore"):
                x = np.where(abs(p3)>1.e-13,(-p2+sign*roots)/(3*p3),-.5*p1/p2)
            x = np.where((x>0.) & (x<1.),x,0.)
            np.minimum.at(m,rows,((p3*x+p2)*x+p1)*x+a)
    return m>0.


def estimate(q, a, n, count, seed):
    A, weights, m, b = coefficients(q, a, n)
    rng = np.random.default_rng(seed)
    samples=[]
    total=0
    tol=1.e-7
    for k in range(0,count,1024):
        z=rng.standard_normal((min(count-k,1024),len(b)))
        t=z@b
        poly=(z @ weights.reshape(-1,len(b)).T).reshape(-1,len(A),4)+m
        # The existing field realization equals A(s)*t + B(s) exactly.
        p, lo, hi, ref=integrate(poly-t[:,None,None]*A,A,tol)
        visible=clear(poly)
        if ((visible & (t+hi<0)) | (~visible & (t+lo>0))).any():
            raise AssertionError("A sampled root disagrees with the conditional interval")
        samples.append(np.stack((p,visible.astype(float)),axis=1))
        total+=ref
    cond,binary=np.concatenate(samples).T
    se=(cond-binary).std(ddof=1)/math.sqrt(count)
    if abs((cond-binary).mean())>6*se:
        raise AssertionError("Mean shift larger than expected")
    return dict(a=a,q=q,n=n,seed=seed,count=count,conditional=cond.mean(),binary=binary.mean(),
                conditional_var=cond.var(ddof=1),binary_var=binary.var(ddof=1),
                paired_se=se,variance_ratio=binary.var()/cond.var(),
                refined_intervals_per_ray=total/count,threshold_tolerance=tol)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples",type=int,default=131072)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i,q in enumerate(GAP):
        row=estimate(q,.5,COUNT,args.samples,239721+i)
        print(q, row["conditional"], row["binary"], row["variance_ratio"],flush=True)
        rows.append(row)
    (OUT/"conditional.json").write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf8")
