"""Finite differences, analytic limits and reciprocity of the training operator."""
import time

import numpy as np
from scipy.special import ndtr
import torch

from Fields import local, OUT
from Line import bounds, clear


def test():
    data=torch.from_numpy(np.load(OUT/'train.npy')[:8192]).cuda()
    torch.manual_seed(784)
    for mode in range(5):
        label=['macro','single','dual','dual','dual'][mode]
        grid=torch.from_numpy(local(label,16)).cuda()
        if mode>=3:
            grid[...,1].uniform_(-1.,1.)
        limits=bounds(grid)
        # Pad the envelope so perturbations below are safe and have fixed spacing.
        limits[0]*=1.02
        limits[1]*=.98
        rays=data[:600]
        grid.requires_grad_()
        def predict(g):return clear(g,rays,mode,6713,.8,limits)
        y=predict(grid)
        grad,=torch.autograd.grad(y.sum(),[grid])
        assert torch.isfinite(grad).all()
        axis=[]
        for cols in ([0],[1],[2,3,4],[5,6,7]):
            if mode<2 and cols[0] in (1,5): continue
            d=torch.zeros_like(grid)
            d[...,cols]=torch.sign(grad[...,cols])
            if cols[0]>=2: d[...,cols]*=grid.detach()[...,cols]
            eps=.0005
            exact=(grad*d).sum().item()
            numeric=((predict(grid.detach()+eps*d)-predict(grid.detach()-eps*d)).sum()/(2*eps)).item()
            axis.append((round(exact,4),round(numeric,4)))
            assert exact>0 and abs(numeric-exact)<max(.02,.01*exact), (mode,axis)
        if not mode:
            reverse=rays.clone()
            reverse[:,:3]+=reverse[:,3:6]*reverse[:,6:7]
            reverse[:,3:6]*=-1.
            torch.testing.assert_close(clear(grid,reverse,mode,913,.8,limits),y,rtol=3.e-5,atol=3.e-6)
        print(mode,'gradient checks',axis,flush=True)
        # At zero distance the unconditional void probability equals Phi(u).
        fixed=grid.detach().clone()
        fixed[...,0]=.45
        fixed[...,2:5]=.01
        fixed[...,5:]=.0001
        if mode==3: fixed[...,1]=-.7
        cutoff=data.clone()
        cutoff[:,6]=0.
        vals=[clear(fixed,cutoff,mode,seed).mean() for seed in range(12)]
        point=torch.stack(vals).mean().item()
        assert abs(point-ndtr(.45))<.003
        if not mode:
            p=ndtr(.45)
            rate=np.exp(-.45**2/2)/(20.*np.pi*p)
            torch.testing.assert_close(clear(fixed,data,mode,56)[:,0],p*torch.exp(-rate*data[:,6]),
                                       atol=2e-6,rtol=1.e-5)
        if mode==2:
            # Setting the second amplitude to zero must give the single law.
            fixed[...,1]=0.
            a=torch.stack([clear(fixed,data,1,k).mean() for k in range(12)]).mean().item()
            b=torch.stack([clear(fixed,data,2,k).mean() for k in range(12)]).mean().item()
            assert abs(a-b)<.002, (a,b)
        torch.cuda.synchronize()
        start=time.perf_counter()
        for k in range(30):
            p=clear(grid,data,mode,k)
            torch.autograd.grad(p.mean(),[grid])
        torch.cuda.synchronize()
        print('zero-length T',point,'ms / 8192',round((time.perf_counter()-start)*1000/30,3),flush=True)

    from Fit import grid_setup,decode,crop
    parallel=data[:2].clone()
    parallel[:,:3]=250.
    parallel[:,3:6]=0.
    parallel[:,5]=torch.tensor([1.,-1.],device=data.device)
    parallel[:,6]=100.
    torch.testing.assert_close(crop(parallel,16,'cell')[:,6],data.new_full((2,),31.25*.99999))
    # Deliberately exceed the per-ray shared noise buffer. The nonfinite
    # probability flags the unsupported domain and its saved adjoint is empty.
    too_fine=fixed.clone()
    too_fine[...,2:5]=1.e4
    too_fine.requires_grad_()
    failed=clear(too_fine,parallel,3,8)
    assert failed.isnan().all()
    assert torch.autograd.grad(failed.sum(),[too_fine])[0].count_nonzero()==0
    init,_,base=grid_setup('four',16)
    g=decode(init,base,'four')[0].detach().requires_grad_()
    limits=bounds(g)
    limits[::2]*=1.05
    limits[1::2]*=.95
    def four(grid):
        return clear(grid,data[:900],5,4441,.8,limits)
    grad,=torch.autograd.grad(four(g).sum(),[g])
    for i in (0,1):
        for start,end in [(0,1),(1,2),(2,5),(5,8)]:
            d=torch.zeros_like(g)
            s=slice(start,end)
            d[i,...,s]=torch.sign(grad[i,...,s])
            if start>=2: d[i,...,s]*=g.detach()[i,...,s]
            eps=.0005
            exact=(grad*d).sum().item()
            numeric=((four(g.detach()+eps*d)-four(g.detach()-eps*d)).sum()/(2*eps)).item()
            assert exact>0 and abs(numeric-exact)<max(.02,.01*exact), (i,start,exact,numeric)
    print('Four-scale angles, precisions and location gradient checks passed.')


if __name__=='__main__':
    test()
