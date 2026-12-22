"""Compute the actual tapered finite-lattice correlations learned on long CT flights.

Use five 128 or 224 um point pairs per line, without mixing neighboring lines.
The sign and magnitude of theta alone are not measurements of correlation.
"""
import csv

import numpy as np
from scipy.ndimage import map_coordinates

from Rays import OUT


def weights(x,center,width):
    z=(x-center)*width
    v=np.clip(2.*(3.-abs(z)),0.,1.)
    return .893243842*np.sqrt(width)*np.exp(-z*z)*v*v*(3.-2.*v)


def gram(q,envelope,t):
    """Finite white noise support. Accumulate all 9 variances and 5 covariances."""
    step=.4995/np.sqrt(envelope)
    f=np.broadcast_to(t/step,q.shape)
    h=step*np.sqrt(q)
    pad=int(np.ceil(3./h.min()))+1
    ix=np.arange(-pad,pad+1)
    a=np.empty_like(q)
    c=np.empty_like(q[:,:5])
    for begin in range(0,len(q),512):
        k=slice(begin,begin+512)
        coord=f[k,:,None]
        width=h[k,:,None]
        centers=np.floor(coord)+ix
        w=weights(centers,coord,width)
        a[k]=np.sum(w*w,axis=-1)
        v=weights(centers[:,:5],coord[:,4:],width[:,4:])
        c[k]=np.sum(w[:,:5]*v,axis=-1)
    return a,c


def correlations(grid,r):
    direction=r[0,3:6].astype(float)
    assert np.all(direction==r[:,3:6]) and np.all(r[0,6]==r[:,6])
    times=np.linspace(0.,float(r[0,6]),9)
    pos=r[:,None,:3]+times[None,:,None]*direction
    p=pos[:,:,::-1].transpose(2,0,1)*((len(grid)-1)/500.)
    def interp(v): return map_coordinates(v,p,order=1,mode='nearest')
    theta=interp(grid[...,1])
    variance=np.zeros_like(theta)
    cross=np.zeros_like(theta[:,:5])
    folded=np.zeros_like(cross)
    for start,amp in [(2,np.cos(theta)),(5,np.sin(theta))]:
        tensor=grid[...,start:start+3]
        q=interp((tensor*direction**2).sum(-1))
        envelope=(tensor.max(axis=(0,1,2))*direction**2).sum()
        a,c=gram(q,envelope,times)
        variance+=a*amp**2
        contrib=c*amp[:,:5]*amp[:,4:]
        cross+=contrib
        folded+=abs(contrib)
    denom=np.sqrt(variance[:,:5]*variance[:,4:])
    assert abs(variance-1.).max()<1.e-4
    assert np.all(abs(cross)<=folded+1.e-13) and np.all(folded<=denom+1.e-9)
    return cross/denom,folded/denom


def stats(p,q,truth,rho,rectified):
    prob=p.mean(0)
    delta=q.mean(0)-prob
    brier=lambda z:(z[0]-truth)*(z[1]-truth)
    effect=brier(q)-brier(p)
    result=dict(pairs=rho.size,negative_pct=100.*np.mean(rho < -1.e-6),
                below_minus_01_pct=100.*np.mean(rho<-.1),rho_min=rho.min(),
                rho_q05=np.quantile(rho,.05),rho_median=np.median(rho),
                rho_folded_q05=np.quantile(rectified,.05),
                ray_negative_pct=100.*np.mean(np.min(rho,1)<-.1),
                delta_T_pp=100.*delta.mean(),delta_Brier=effect.mean())
    for name,select in [('neg',rho.min(1)<-.1),('rest',rho.min(1)>=-.1)]:
        for k,values in [('delta_T_pp',100.*delta),('delta_Brier',effect),('ref_T_pct',100.*truth)]:
            result[name+'_'+k]=values[select].mean() if select.any() else None
    return result


def main():
    source=dict(np.load(OUT/'test.npz'))
    ix=[i for i,k in enumerate(source['keys']) if k.endswith('_LR') and k.split('_')[0] in ('axial','near','tilt')]
    rays=source['rays'][ix]
    y=rays[:,:,7]>rays[:,:,6]
    rows=[]
    for n in [16,8,32]:
        grid=np.load(OUT/f'full/free-{n}.npz')['grids'][0].astype(float)
        p,q=[np.load(OUT/f'test/full_{m}-{n}.npz')['prob'][:,ix].astype(float) for m in ('free','absfree')]
        pairs=[]
        for i,j in enumerate(ix):
            rho,rectified=correlations(grid,rays[i])
            pairs.append((rho,rectified))
            row=stats(p[:,i],q[:,i],y[i],rho,rectified)
            rows.append(dict(n=n,window=source['keys'][j],**row))
        rho,folded=map(np.concatenate,zip(*pairs))
        result=stats(p.reshape(2,-1),q.reshape(2,-1),y.ravel(),rho,folded)
        rows.append(dict(n=n,window='all',**result))
        print(n,{k:round(float(v),6) for k,v in result.items() if v is not None},flush=True)
    with (OUT/'test/correlations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
