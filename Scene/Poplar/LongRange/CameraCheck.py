"""Cross-check the quadrature surrogate against independent native cubic intersections."""
import argparse
import csv
import sys

import numpy as np
import torch

from Evaluate import TEST_MODES, OUT, fields, predict
from Rays import HERE

sys.path.insert(0,str(HERE.parent))
from Report import silhouette, VIEWS
sys.path.pop(0)


def camera_rays(w,angle,roi,spp,seed):
    rng=np.random.default_rng(seed)
    y,x=np.nonzero(roi)
    x,y=(np.broadcast_to(a,(spp,len(a)))+.5+rng.triangular(-1.,0.,1.,(spp,len(a))) for a in (x,y))
    x=((x/w-.5)/3.).ravel()
    y=((.5-y/w)/3.).ravel()
    a=np.deg2rad(angle)
    s,c=np.sin(a),np.cos(a)
    eye=500.*np.array([.5+4.*s,.5,.5+4.*c])
    v=np.column_stack([x*c-s,y,-s*x-c])
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    t0,t1=-eye/v,(500.-eye)/v
    entry=np.minimum(t0,t1).max(1)
    exit=np.maximum(t0,t1).min(1)
    assert (exit>entry).all()
    r=np.column_stack((np.clip(eye+v*entry[:,None],0.,500.),v,exit-entry,np.zeros_like(exit)))
    return torch.from_numpy(r.astype('f')).cuda()


def block(p,roi):
    a=np.zeros_like(roi,float)
    a[roi]=p
    count=roi.reshape(16,10,16,10).sum((1,3))
    val=a.reshape(16,10,16,10).sum((1,3))
    return val[count>=60]/count[count>=60]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods',nargs='+',default=['macro','single','dual','free','signed'])
    p.add_argument('--levels',type=int,nargs='+',default=[8,16,32])
    p.add_argument('--samples',type=int,default=32)
    p.add_argument('--run',default='full')
    p.add_argument('--renders',default='render')
    args=p.parse_args()
    rows=[]
    for name,angle in VIEWS.items():
        roi=silhouette(160,angle)
        rays=camera_rays(160,angle,roi,args.samples,20872)
        for n in args.levels:
            for method in args.methods:
                tag=f'{method}-{n}-{name}'
                ref=np.load(OUT/args.renders/(tag+'.npz'))
                native=1.-ref['hit'][roi].astype(float)
                values={}
                for step in (.8,.4,.2):
                    p=predict(fields(args.run,method,n),rays,TEST_MODES[method],1,step,110357)
                    values[step]=p.view(args.samples,-1,2).mean((0,2)).cpu().numpy()
                def err(a,b):
                    return 100.*np.mean(np.abs(block(a,roi)-block(b,roi)))
                fine=values[.2]
                row=dict(n=n,method=method,view=name,native_spp=int(ref['spp']),
                         native_T=100.*native.mean(),fine_T=100.*fine.mean(),
                         bias_pp=100.*(fine-native).mean(),
                         coarse_change_pp=100.*(values[.8]-fine).mean(),
                         medium_change_pp=100.*(values[.4]-fine).mean(),
                         block_native_mae=err(native,fine),block_step_mae=err(values[.8],fine))
                rows.append(row)
                print(tag,'bias, step drift, block MAE',*[round(row[k],4) for k in
                      ('bias_pp','coarse_change_pp','block_native_mae')],flush=True)
    with (OUT/args.renders/'quadrature.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
