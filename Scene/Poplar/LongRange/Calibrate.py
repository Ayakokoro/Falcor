"""Diagnostic *in-sample* calibration of one rare region in the full 32^3 scene.

Compare a single centered coarse ray law to a spatially resolved aperture.
Only the three contiguous survival probabilities enter this local loss.
"""
import argparse
import csv
import json
import math

import numpy as np
import torch

from Cases import observed
from Evaluate import fields, predict, MODES
from Fit import grid_setup, decode, project
from Line import clear
from Windows import windows, flights
from Rays import OUT, SCAN


def probes(case,aperture):
    r=np.asarray(flights(case))
    if aperture=='center':
        r=r.mean(axis=1,keepdims=True).repeat(r.shape[1],axis=1)
    return torch.from_numpy(r).cuda()


def tune(case,method,aperture,target,steps):
    _,_,base=grid_setup(method,32)
    old=torch.from_numpy(fields('full',method,32)).cuda()
    init=old.clone()
    init[...,2:]=torch.log(torch.rsqrt(init[...,2:])/base)
    theta=init.clone().requires_grad_()
    opt=torch.optim.Adam([theta],lr=.05,fused=True)
    mode=MODES[method]
    goal=torch.as_tensor(target[3:],dtype=torch.float32,device='cuda')
    rays=probes(case,aperture)[3:].repeat(1,4,1).reshape(-1,8)
    rng=np.random.default_rng(12598)
    for j in range(steps):
        opt.param_groups[0]['lr']=.05*(.06+.94*.5*(1.+math.cos(math.pi*j/steps)))
        opt.zero_grad(set_to_none=True)
        g=decode(theta,base,method)
        seeds=rng.integers(2**32,size=len(g))
        out=sum(clear(gg,rays,mode,int(seed),.65) for gg,seed in zip(g,seeds))/len(g)
        prob=out.view(3,-1,2,2).mean((1,3))
        e=prob-goal[:,None]
        loss=(e[:,0]*e[:,1]).sum()
        # Only nodes touched by these windows can receive a gradient.
        (loss+1.e-8*torch.sum((theta-init)**2)).backward()
        with torch.no_grad():
            opt.step()
            project(theta,method)
    result=decode(theta.detach(),base,method)
    touched=(abs(theta.detach()-init)>1.e-5).any(dim=(0,4))
    return result.cpu().numpy(),int(touched.sum().item())


def assess(grids,case,method,aperture):
    ray=probes(case,aperture).repeat(1,24,1).reshape(-1,8)
    return predict(grids,ray,MODES[method],12,.4,99219).view(6,-1).mean(1).cpu().numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=900)
    p.add_argument('--names',nargs='+',default=['negative'])
    p.add_argument('--methods',nargs='+',default=['macro','single','dual','free','signed','mix'])
    p.add_argument('--out',default='calibration')
    args=p.parse_args()
    folder=OUT/args.out
    folder.mkdir(parents=True,exist_ok=True)
    data=windows()
    void=~np.load(SCAN)['solid']
    output=[]
    for name in args.names:
        case=data[name]
        i,j,k=case['planes']
        other=dict(case,planes=[i+8,j-8,k-12])
        target=observed(void,case).mean(1)
        held=observed(void,other).mean(1)
        for aperture in ('center','footprint'):
            for method in args.methods:
                g,touched=tune(case,method,aperture,target,args.steps)
                np.savez_compressed(folder/f'{name}_{aperture}_{method}.npz',grids=g)
                p=assess(g,case,method,aperture)
                q=assess(g,other,method,aperture)
                v=assess(g,case,method,'footprint') if aperture=='center' else p
                row=dict(window=name,aperture=aperture,method=method,steps=args.steps,nodes=touched,
                         **dict(zip(('A','B','C','L','R','LR'),p.tolist())),
                         fit_pp=float(100.*abs(p[3:]-target[3:]).max()),
                         cuts_pp=float(100.*abs(p[:3]-target[:3]).mean()),
                         aperture_pp=float(100.*abs(v[3:]-target[3:]).mean()),
                         shifted_pp=float(100.*abs(q[3:]-held[3:]).mean()))
                print(name,aperture,method,np.round(p[3:],4),round(row['fit_pp'],3),
                      round(row['shifted_pp'],3),touched,flush=True)
                output.append(row)
                (folder/'results.json').write_text(json.dumps(output,indent=2))
    with (folder/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__=='__main__':
    main()
