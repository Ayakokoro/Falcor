"""Probe the actual 3-D fits on the selected rare CT windows, without refitting."""
import csv
import json

import numpy as np
import torch

from Cases import observed
from Evaluate import fields, predict, TEST_MODES
from Rays import SCAN, OUT


def windows():
    neg=json.loads((OUT/'bounds.json').read_text())['positive']
    three=json.loads((OUT/'intervals.json').read_text())['scan']['128']
    return dict(negative=neg,positive=dict(planes=[0,128,256],x=[437,453],y=[16,31]),cuts=three)


def flights(w):
    rect=w.get('footprint',w)
    y,x=np.mgrid[slice(*rect['y']),slice(*rect['x'])]
    xy=np.column_stack((x.ravel(),y.ravel()))+.5
    i,j,k=w['planes']
    out=[]
    for a,b in [(i,i),(j,j),(k,k),(i,j),(j,k),(i,k)]:
        v=np.zeros((len(xy),8),'f')
        v[:,:2]=xy
        v[:,2]=a+.5
        v[:,5]=1.
        v[:,6]=b-a
        out.append(v)
    return out


def row(name,n,model,obs):
    a,b,c,l,r,t=obs
    return dict(window=name,level=n,model=model,A=a,B=b,C=c,L=l,R=r,both=t,
                cov=t-l*r,excess=t-l*r/b if b>1.e-8 else 0.)


def main():
    void=~np.load(SCAN)['solid']
    data=windows()
    rays=[]
    rows=[]
    for k,w in data.items():
        o=observed(void,w)
        rows.append(row(k,500,'ct',o.mean(1)))
        rays+=flights(w)
    ids=np.cumsum([0]+[len(r) for r in rays])[:-1]
    device=torch.from_numpy(np.vstack(rays)).cuda()
    # Independent lattice draws are batched over many copies of the same
    # rays, including the full extent of each selected CT footprint.
    repeats=48
    expanded=device.repeat(repeats,1)
    for n in (8,16,32):
        for method in ('macro','single','dual','free','signed','mix','mixdual','absfree'):
            values=predict(fields('full',method,n),expanded,TEST_MODES[method],
                           pairs=12,step=.5,seed=1488671)
            a=values.cpu().numpy().reshape(repeats,-1,2).mean(axis=(0,2),dtype=float)
            grouped=np.add.reduceat(a,ids)/np.array([len(r) for r in rays])
            for k,y in zip(data,grouped.reshape(-1,6)):
                rows.append(row(k,n,method,y))
                if k=='negative':print(n,method,*np.round(y[3:],4),flush=True)
    with (OUT/'test/windows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
