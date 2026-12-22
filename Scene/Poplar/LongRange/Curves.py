"""Independent volume-wide lineal-path curves from *all* axial void runs.

A length d connects CT centers with index difference d. All valid start
indices have equal weight. The distribution of valid starts changes with d.
"""
import argparse
import csv

import numpy as np
import torch
from scipy.stats import qmc

from Evaluate import fields, predict, TEST_MODES
from Rays import SCAN, OUT

DEPTH=[0,1,2,4,8,16,24,32,48,64,96,128,160,192,224,256,320,384,448,480,499]
DIRECTIONS={'X':DEPTH[:13],'Y':DEPTH[:13],'Z':DEPTH}


def lineal(void,axis):
    # A run of length m contributes max(m-d,0) clear segments.
    n=len(void)
    rows=np.moveaxis(void,axis,-1)
    count=np.zeros(n+1,dtype=np.int64)
    for i in range(0,len(rows),12):
        r=rows[i:i+12].reshape(-1,n)
        changes=np.flatnonzero(np.diff(np.pad(r,((0,0),(1,1))),axis=1))
        count+=np.bincount(changes[1::2]-changes[::2],minlength=n+1)
    d=np.arange(n)
    lengths=np.arange(n+1)
    t=(np.maximum(lengths[None,:]-d[:,None],0)@count)/((n-d)*n*n)
    np.testing.assert_allclose(t[[0,-1]],[void.mean(),void.all(axis=axis).mean()])
    for lag in (1,128):
        a=rows[:,:,0:n-lag].copy()
        for j in range(1,lag+1):
            a &= rows[:,:,j:n-lag+j]
        np.testing.assert_allclose(t[lag],a.mean())
    return t


def sample(log_samples):
    batches=[]
    for axis,(name,depths) in enumerate(DIRECTIONS.items()):
        unit=qmc.Sobol(4,scramble=True,seed=928+axis).random_base2(log_samples)
        v=np.zeros((len(unit),8),'f')
        v[:,3+axis]=np.where(unit[:,3]<.5,1.,-1.)
        for d in depths:
            r=v.copy()
            r[:,:3]=np.floor(unit[:,:3]*500.)+.5
            r[:,axis]=np.floor(unit[:,axis]*(500-d))+.5+d*(v[:,3+axis]<0.)
            r[:,6]=d
            batches.append(r)
    return torch.from_numpy(np.vstack(batches)).cuda()


def truth():
    void=~np.load(SCAN)['solid']
    exact={name:lineal(void,2-k) for k,name in enumerate(DIRECTIONS)}
    np.savez(OUT/'exact-curves.npz',**exact)
    for name,t in exact.items():
        print(name,'all voxel centers',t[[0,16,128,256,448,499]],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ct',action='store_true')
    p.add_argument('--samples',type=int,default=13)
    p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--methods',nargs='+',default=['macro','single','dual','signed','free','mixdual'])
    p.add_argument('--runs',nargs='+',default=['local','full'])
    p.add_argument('--output',default='curves.csv')
    args=p.parse_args()
    if args.ct:
        truth()
        return
    t=dict(np.load(OUT/'exact-curves.npz'))
    rays=sample(args.samples)
    rows=[]
    for n in (8,16,32):
        for run in args.runs:
            methods=['macro','single','dual'] if run=='local' else args.methods
            for method in methods:
                value=predict(fields(run,method,n),rays,TEST_MODES[method],args.pairs,.5,233441)
                m=value.view(-1,2**args.samples,2).mean(dim=1).cpu().numpy()
                i=0
                for name,depths in DIRECTIONS.items():
                    a=m[i:i+len(depths)]
                    i+=len(depths)
                    for d,(b,c) in zip(depths,a):
                        rows.append(dict(source=run,level=n,method=method,axis=name,length=d,
                                         truth=t[name][d],estimate=(b+c)/2.,mc_halfdiff=(b-c)/2.))
                    if name=='Z':
                        print(n,run,method,'MAE and 499 um transmission',
                              np.round(np.mean(abs(t[name][depths]-a.mean(1)))*100.,3),
                              round(float(a[-1].mean())*100.,3),flush=True)
    (OUT/'test').mkdir(exist_ok=True,parents=True)
    with (OUT/'test'/args.output).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
