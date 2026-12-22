"""Held-out directional transport errors. All methods use the identical test rays."""
import argparse
import csv
import json

import numpy as np
import torch

from Fit import MODES, DEFAULT
from Fields import local, OUT
from Line import clear, bounds

TEST_MODES=dict(MODES,rectify=4,absfree=4)


def fields(folder,method,n):
    if folder=='local':
        return np.array([local(method,n)])
    name={'rectify':'signed','absfree':'free'}.get(method,method)
    return np.load(OUT/folder/f'{name}-{n}.npz')['grids']


@torch.no_grad()
def predict(grids,rays,mode,pairs,step,seed):
    """Two independent MC means permit de-biasing the quadratic error."""
    probs=torch.zeros((len(rays),2),device=rays.device)
    rng=np.random.default_rng(seed)
    repeats=1 if mode==0 else pairs
    for grid in grids:
        g=torch.from_numpy(grid).cuda()
        limits=bounds(g)
        for _ in range(repeats):
            p=clear(g,rays,mode,int(rng.integers(2**32)),step,limits)
            probs.add_(p.view(-1,2,2).mean(dim=2))
    return probs/(len(grids)*repeats)


def tiles(y,n):
    """Means over the same n x n partition of the normalized transverse domain."""
    width=int(np.sqrt(y.shape[-1]))
    b=width//n
    assert width%n==0
    return y.reshape(*y.shape[:-1],n,b,n,b).mean(axis=(-3,-1))


def measures(pred,y,n):
    p,q=pred
    u=tiles((p+q)/2,n)
    v=tiles(y,n)
    b=(p-y)*(q-y)
    return dict(T_ref=100.*y.mean(),T_model=100.*(p+q).mean()/2.,
                bias=100.*(u-v).mean(),mae=100.*np.abs(u-v).mean(),
                brier=b.mean(),rmse=100.*np.sqrt(max(0.,np.mean((tiles(p,n)-v)*(tiles(q,n)-v)))),
                mc_sd_pp=100.*.5*np.sqrt(np.mean(tiles(p-q,n)**2)))


def directions(probs,ref,keys,n):
    raw={}
    groups={}
    maps=tiles(probs.mean(axis=0),n)
    truth=tiles(ref,n)
    for i,k in enumerate(keys):
        direction,span,part=k.split('_')
        raw[k]=measures(probs[:,i],ref[i],n)
        if part=='short':
            group='point' if span=='0' else 'short'
        else:
            group='side' if direction in ('slant','across') else 'fiber'
            if part=='LR':
                assert keys[i-1]==k[:-2]+'R' and keys[i-2]==k[:-2]+'L'
                a,b,c=maps[i-2:i+1]
                x,y,z=truth[i-2:i+1]
                # Total variation on the four outcomes (clear,clear),
                # (clear,blocked), (blocked,clear), (blocked,blocked).
                l,r,t=a-x,b-y,c-z
                tv=.5*(abs(t)+abs(l-t)+abs(r-t)+abs(l+r-t))
                raw[k].update(joint_tv=100.*tv.mean(),cov_mae=100.*np.abs((c-a*b)-(z-x*y)).mean(),
                              cond_ref=100.*z.mean()/x.mean() if x.mean() else None,
                              cond_model=100.*c.mean()/a.mean() if a.mean() else None)
                group='long' if group=='fiber' else 'side_full'
            else:
                group+='_half'
        groups.setdefault(group,[]).append(k)
    summary={}
    for name,labels in groups.items():
        values=[raw[k] for k in labels]
        summary[name]={k:float(np.mean([v[k] for v in values])) for k in values[0]
                       if all(v[k] is not None for v in values)}
        summary[name]['rows']=len(labels)
    return raw,summary


def evaluate(folder,method,n,rays,test,args):
    key=f'{folder}_{method}-{n}'
    d=OUT/args.out
    d.mkdir(parents=True,exist_ok=True)
    rawpath=d/f'{key}.npz'
    if not args.cached:
        grids=fields(folder,method,n)
        probs=predict(grids,rays,TEST_MODES[method],args.pairs,args.step,args.seed).cpu().numpy().T
        probs=probs.reshape(2,*test['rays'].shape[:2])
        if not (np.isfinite(probs).all() and probs.min()>=0 and probs.max()<=1.):
            raise ValueError('Invalid probabilities. Check parameters and lattice support.')
        np.savez_compressed(rawpath,prob=probs,keys=test['keys'],pairs=args.pairs,step=args.step,seed=args.seed)
    else:
        raw=np.load(rawpath)
        np.testing.assert_array_equal(raw['keys'],test['keys'])
        probs=raw['prob']
    y=test['rays'][:,:,7]>test['rays'][:,:,6]
    raw,summary=directions(probs.astype(float),y,test['keys'],args.tiles)
    info=dict(source=folder,method=method,n=n,tiles=args.tiles)
    meta=dict(**info,groups=summary,windows=raw)
    (d/f'{key}.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    l=summary['long']
    metrics=[l['T_model'],l['mae'],l['brier'],l['joint_tv'],l['cov_mae']]
    metrics.extend(summary[k]['mae'] for k in ('short','point') if k in summary)
    print(key,*(round(itr,5) for itr in metrics),flush=True)
    return [dict(**info,group=name,**row) for name,row in summary.items()]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',default=['local','full'])
    p.add_argument('--out',default='test')
    p.add_argument('--indices',default='test.npz')
    p.add_argument('--levels',nargs='+',type=int,default=[16,8,32])
    p.add_argument('--methods',nargs='+',choices=TEST_MODES,default=DEFAULT)
    p.add_argument('--tiles',type=int,default=16)
    p.add_argument('--pairs',type=int,default=32,help='4 conditional estimates per repeat')
    p.add_argument('--step',type=float,default=.5)
    p.add_argument('--seed',type=int,default=80023)
    p.add_argument('--cached',action='store_true')
    p.add_argument('--summary',default='scores.csv')
    args=p.parse_args()
    test=dict(np.load(OUT/args.indices))
    rays=torch.from_numpy(test['rays'].reshape(-1,8)).cuda()
    rows=[]
    print('method, long T, long MAE, Brier, joint TV, covariance MAE, short MAE, point MAE')
    for n in args.levels:
        for run in args.runs:
            for method in args.methods:
                if run=='local' and method not in ('macro','single','dual'): continue
                rows+=evaluate(run,method,n,rays,test,args)
    with (OUT/args.out/args.summary).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
