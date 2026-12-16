"""Numerical prototype of matching isotropic 3D convolution along one flight.

Independent 1D lattices with smooth unit-length mixing weights approximate
the two missing transverse factors. The Slang plugin is not changed by this test.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"

import argparse
import json
import math
import numpy as np

from Fields import OUT, RATIOS, WIDTH, SUB
from Conditional import clear
from Reference import draws


def responses(ell, rank, ratio):
    """Nyström features of sech(log ell_i - log ell_j) and log-width derivatives."""
    if rank == 1 or ratio == 1:
        return np.ones((len(ell),1)), np.zeros((len(ell),1))
    x = np.log(ell)
    anchor = .5*(1.-np.cos(np.pi*np.arange(rank)/(rank-1)))*np.log(ratio)
    gram = 1./np.cosh(anchor[:,None]-anchor)
    L = np.linalg.cholesky(gram)
    u = x[:,None]-anchor
    r = 1./np.cosh(u)
    y = np.linalg.solve(L, r.T).T
    dy = np.linalg.solve(L, (-r*np.tanh(u)).T).T
    norm = np.linalg.norm(y,axis=1,keepdims=True)
    h = y/norm
    return h,(dy-h*(h*dy).sum(axis=1,keepdims=True))/norm


def rows(length, ratio, rank):
    # Include each plateau face and each source knot with the phase imposed by
    # the entry ramp. This is the actual segmentation of Sweep.py.
    d=.5
    voxel=length/SUB
    t=np.union1d(np.linspace(0., length, SUB+1), np.arange(d, length+voxel, d)-voxel)
    b=(ratio-1.)/length
    ell=1.+b*t
    radius=math.ceil(3.*ratio/d)
    sources=d*np.arange(-radius,math.ceil((length+voxel)/d)+radius+1)
    x=(t[:,None]+voxel-sources)/ell[:,None]
    v=np.clip(2.*(3.-abs(x)),0.,1.)
    g=.893243842*np.sqrt(d/ell[:,None])*np.exp(-x*x)
    w=g*v*v*(3.-2.*v)
    wx=-2*x*w-12.*g*np.sign(x)*v*(1.-v)
    wt=(wx+b*(-.5*w-x*wx))/ell[:,None]
    h,dh=responses(ell,rank,ratio)
    if np.max(abs((h*dh).sum(axis=1)))>1.e-8:
        raise ValueError("Invalid unit-vector derivative")
    values=w[:,:,None]*h[:,None,:]
    slopes=wt[:,:,None]*h[:,None,:]+w[:,:,None]*(dh*(b/ell[:,None]))[:,None,:]
    V,D=values.reshape(len(t),-1), slopes.reshape(len(t),-1)
    # Estimate off-node covariance error against the exact restriction too.
    dt=np.diff(t)[:,None]
    mid=.5*(V[1:]+V[:-1])+.125*dt*(D[:-1]-D[1:])
    pos=np.r_[t,.5*(t[1:]+t[:-1])]
    e=1.+b*pos
    s=e[:,None]**2+e**2
    target=(2*e[:,None]*e/s)**1.5*np.exp(-(pos[:,None]-pos)**2/s)
    points=np.vstack((V,mid))
    error=points@points.T-target
    return np.vstack((V,D)),dt.T,abs(error).max(),np.sqrt(np.mean(error**2))


def simulate(n, seed):
    ref=json.loads((OUT/"reference.json").read_text(encoding="utf8"))["data"]
    rng=np.random.default_rng(seed)
    for length in WIDTH:
        for ratio in RATIOS[1:]:
            truth=next(x["d3"]["T"] for x in ref if x["kind"]=="scale" and x["a"]==length and x["q"]==ratio)
            for rank in (1,2,4,6,8):
                A,width,kmax,krms=rows(length,ratio,rank)
                count=0
                # Sampling the smaller Gram matrix gives the identical joint
                # Gaussian law as drawing all independent streams explicitly.
                # Normalize before diagonalization. A rapid width ramp can
                # have slope variance over 5000 times the value variance.
                sd=np.linalg.norm(A,axis=1)
                rows_unit=A/sd[:,None]
                for batch in draws(rows_unit@rows_unit.T,n,rng):
                    y,dy=np.hsplit(batch*sd,2)
                    poly=np.stack([y[:,:-1],y[:,:-1]+dy[:,:-1]*width/3.,
                                   y[:,1:]-dy[:,1:]*width/3.,y[:,1:]],axis=2)
                    count+=int(np.count_nonzero(clear(poly)))
                T=count/n
                yield dict(length=length,ratio=ratio,rank=rank,T=T,reference=truth,abs_error=abs(T-truth),
                           cov_max=kmax,cov_rmse=krms)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples",type=int,default=524288)
    p.add_argument("--seed",type=int,default=121002)
    args=p.parse_args()
    results=[]
    for row in simulate(args.samples,args.seed):
        print(row["length"],row["ratio"],row["rank"],"T",row["T"],"max",row["cov_max"],flush=True)
        results.append(row)
    (OUT/"width.json").write_text(json.dumps(dict(seed=args.seed, samples=args.samples, rows=results),
                                             indent=2, allow_nan=False),encoding="utf8")
