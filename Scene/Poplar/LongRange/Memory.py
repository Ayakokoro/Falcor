"""Measure the impact of cutting every long path once at its middle.

Use a cap correction T_L T_R / p_B for a fresh suffix conditioned on air at B.
Dividing *after* spatial pooling is different from doing so at a fixed ray.
"""
import argparse
import csv

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import ndtr

from Evaluate import OUT, fields, tiles, DEFAULT


def ratio(a,b,c):
    return np.divide(a*b,c,out=np.zeros_like(a),where=c>0.)


def memory(prob,ref,rays,keys,grids,n):
    long=[i for i,k in enumerate(keys) if k.endswith('_LR') and
          k.split('_')[0] in ('axial','near','tilt')]
    i=np.array(long)
    # Midpoint air probabilities. The continuous normalization is used here.
    # The tapered half-step lattice is within a few ppm of unit variance.
    if grids.ndim==6: grids=grids[:,0] # first of the two parameter volumes in the four-lobe fit
    mid=rays[i-1,:,:3][:,:,::-1].transpose(2,0,1)*(float(len(grids[0])-1)/500.)
    mid_p=sum(ndtr(map_coordinates(g[...,0],mid,order=1,mode='nearest')) for g in grids)/len(grids)
    l,r,t=prob[i-2],prob[i-1],prob[i]
    a,b,c=tiles(ref[i-2],n),tiles(ref[i-1],n),tiles(ref[i],n)
    d=tiles(rays[i-1,:,7]>0,n)
    # With deterministic CT samples p_B is 0 or 1. Measure the empirical
    # conditional dependence over a footprint, never per fine CT ray.
    true_excess=c-ratio(a,b,d)
    predicted=tiles(t,n)
    markov=tiles(ratio(l,r,mid_p),n)
    pooled=ratio(tiles(l,n),tiles(r,n),tiles(mid_p,n))
    metrics=dict(truth=c,raw=predicted,restarted=markov,
                 restart_mae=np.abs(markov-c),raw_mae=np.abs(predicted-c),
                 restart_change=np.abs(markov-c)-np.abs(predicted-c),
                 within_ray=predicted-markov,within_ray_abs=np.abs(predicted-markov),
                 pooled_truth=true_excess,pooled_pred=predicted-pooled,
                 pooled_error=np.abs(predicted-pooled-true_excess))
    out=[]
    for j in range(len(long)+1):
        vals={k:100.*(v[j] if j<len(long) else v).mean() for k,v in metrics.items()}
        out.append(dict(window=keys[long[j]] if j<len(long) else 'mean',**vals))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',default=['full'])
    p.add_argument('--methods',nargs='+',default=[*DEFAULT,'rectify'])
    p.add_argument('--levels',nargs='+',type=int,default=[8,16,32])
    p.add_argument('--results',default='test')
    p.add_argument('--output',default='memory.csv')
    args=p.parse_args()
    t=dict(np.load(OUT/'test.npz'))
    r=t['rays']
    y=r[:,:,7]>r[:,:,6]
    rows=[]
    print('source, n, method, uninterrupted MAE, cut MAE, mean change T, |effect|, pooled residual error')
    for n in args.levels:
        for run in args.runs:
            for method in args.methods:
                f=OUT/args.results/f'{run}_{method}-{n}.npz'
                with np.load(f) as file:
                    prob=file['prob'].astype(float).mean(0)
                    np.testing.assert_array_equal(file['keys'],t['keys'])
                ms=memory(prob,y,r,t['keys'],fields(run,method,n),16)
                rows.extend(dict(source=run,n=n,method=method,**m) for m in ms)
                print(run,n,method, *[round(ms[-1][k],4) for k in (
                    'raw_mae','restart_mae','within_ray','within_ray_abs','pooled_error')])
    with (OUT/args.results/args.output).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
