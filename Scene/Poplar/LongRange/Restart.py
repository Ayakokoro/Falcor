"""Intervene at every kth voxel face, keeping all trained parameters fixed.

For each subflight draw independent noise conditional on the entrance being
void. The product of conditional transmissions is computed per ray, before
averaging over the footprint. This is a diagnostic and does not alter rendering.
"""
import argparse
import csv

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import ndtr
import torch

from Evaluate import fields, predict, TEST_MODES, tiles, OUT


def pieces(rays,n,stride):
    """Consecutive blocks, in ray order. Simultaneous face hits count once."""
    o,d,span=rays[:,:3].astype(float),rays[:,3:6].astype(float),rays[:,6].astype(float)
    assert np.all(span>0.)
    faces=np.arange(1,n,dtype=float)*500./n
    with np.errstate(divide='ignore',invalid='ignore'):
        t=((faces-o[...,None])/d[...,None]).reshape(len(o),-1)
    internal=(t>1.e-8)&(t<span[:,None]-1.e-8)
    t[~internal]=np.inf
    t.sort(axis=1)
    # Count grid edges and corners only once. Start a fresh group at entry.
    unique=np.isfinite(t)&np.column_stack((np.ones(len(o),bool),t[:,1:]>t[:,:-1]+1.e-8))
    skip=unique.cumsum(axis=1)%stride!=0
    start=np.column_stack((np.zeros(len(o)),t))
    mask=np.column_stack((np.ones(len(o),bool),unique&~skip))
    idx,j=np.nonzero(mask)
    cuts=np.flatnonzero(j==0)
    a=start[idx,j]
    b=np.roll(a,-1)
    b[np.r_[cuts[1:]-1,len(a)-1]]=span
    assert np.all(a<b)
    np.testing.assert_allclose(np.add.reduceat(b-a,cuts),span)
    parts=rays[idx].copy()
    parts[:,:3]=o[idx]+a[:,None]*d[idx]
    parts[:,6]=b-a
    # The CT distance column is not used for prediction.
    parts[:,7]=np.inf
    return parts,cuts


def restart(grids,mode,parts,starts,pairs,step,seed):
    assert len(grids)==1, 'Choose a single GP, not a mixture'
    g=grids[0] if mode!=5 else grids[0,0]
    coords=parts[:,2::-1].astype(float).T*((len(g)-1)/500.)
    p=ndtr(map_coordinates(g[...,0].astype(float),coords,order=1,mode='nearest'))
    p[starts]=1. # The first interval already includes its entry cap.
    prob=predict(grids,torch.from_numpy(parts).cuda(),mode,pairs,step,seed).cpu().numpy()
    # Independent sub-estimates within each product and between columns.
    # Avoid clamping the factors or their products, which would bias the test.
    est=np.multiply.reduceat(prob.astype(float)/p[:,None],starts,axis=0)
    assert np.isfinite(est).all() and est.min()>=0
    return est.T


def metrics(p,base,truth):
    a,b=tiles(p,16)
    u=tiles(base,16).mean(0)
    t=tiles(truth,16)
    v=.5*(a+b)
    err=abs(v-t)
    values=dict(continuous=100.*u.mean(axis=(1,2)),reset=100.*v.mean(axis=(1,2)),
                continuous_mae=100.*abs(u-t).mean(axis=(1,2)),reset_mae=100.*err.mean(axis=(1,2)),
                change_abs=100.*abs(v-u).mean(axis=(1,2)),change=100.*(v-u).mean(axis=(1,2)),
                mc_sd_pp=50.*np.sqrt(np.mean((a-b)**2,axis=(1,2))),
                brier=((p[0]-truth)*(p[1]-truth)).mean(1))
    return [{k:v[i] if i<len(t) else v.mean() for k,v in values.items()} for i in range(len(t)+1)]


def check():
    # An axial path and a corner-to-corner path have the same number of cells.
    rays=np.array([[500,250,0,-1,0,0,500,0],[0,0,0,*([1./np.sqrt(3)]*3),500.*np.sqrt(3),0]])
    for k in (1,2,4,9):
        r,a=pieces(rays,8,k)
        np.testing.assert_array_equal(np.diff(np.r_[a,len(r)]),np.full(2,int(np.ceil(8./k))))
    # Analytic cap correction reproduces the undivided probability for a
    # constant local rate, even for oblique flights and partial last cells.
    r,a=pieces(rays.astype('f'),8,1)
    g=np.ones((1,9,9,9,8),'f')
    g[...,2:]=.01
    est=restart(g,0,r,a,1,.5,17)
    truth=predict(g,torch.from_numpy(rays.astype('f')).cuda(),0,1,.5,17).cpu().numpy().T
    np.testing.assert_allclose(est,truth,rtol=1.e-5,atol=1.e-7)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=['macro','single','dual','free','absfree','four','signed'],
                        default=['macro','single','dual','free','absfree','four'])
    parser.add_argument('--levels',nargs='+',type=int,choices=[8,16,32],default=[16,8,32])
    parser.add_argument('--stride',nargs='+',type=int,default=[4,2,1])
    parser.add_argument('--run',default='full')
    parser.add_argument('--pairs',type=int,default=32)
    parser.add_argument('--step',type=float,default=.5)
    parser.add_argument('--seed',type=int,default=609821)
    parser.add_argument('--output',default='restart.csv')
    args=parser.parse_args()
    assert min(args.stride)>0 and args.pairs>=1 and args.step>0.
    check()
    data=dict(np.load(OUT/'test.npz'))
    groups=np.array([i for i,k in enumerate(data['keys']) if k.endswith('_LR')
                     and k.split('_')[0] in ('axial','near','tilt')])
    rays=data['rays'][groups]
    truth=rays[:,:,7]>rays[:,:,6]
    keys=list(data['keys'][groups])+['mean']
    rows=[]
    for n in args.levels:
        reference={}
        for stride in args.stride:
            parts,cuts=pieces(rays.reshape(-1,8),n,stride)
            for method in args.methods:
                mode=TEST_MODES[method]
                grids=fields(args.run,method,n)
                # Fresh, similarly resolved reference, independent of the reset estimate.
                if method not in reference:
                    reference[method]=predict(grids,torch.from_numpy(rays.reshape(-1,8)).cuda(),mode,
                        args.pairs,args.step,args.seed+1).cpu().numpy().T.reshape(2,*truth.shape)
                ref=reference[method]
                p=restart(grids,mode,parts,cuts,args.pairs,args.step,args.seed).reshape(2,*truth.shape)
                vals=metrics(p,ref,truth)
                count=np.diff(np.r_[cuts,len(parts)]).reshape(truth.shape).mean(1)
                for k,r,num in zip(keys,vals,np.r_[count,count.mean()]):
                    rows.append(dict(run=args.run,n=n,stride=stride,method=method,window=k,
                                pieces=num,pairs=args.pairs,step=args.step,seed=args.seed,**r))
                print(n,stride,method,'pieces',round(count.mean(),2),'MAE continuous, reset, |delta|, SD',
                      *[round(vals[-1][k],4) for k in ('continuous_mae','reset_mae','change_abs','mc_sd_pp')],flush=True)
    with (OUT/'test'/args.output).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
