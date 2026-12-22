"""Construct finite-lattice bridges for measured pairs of adjoining CT windows.

Each z profile is fitted to one *compressed* ray law, independently of the 3-D
object fits. The two-end construction uses no supervision at intermediate cuts.
"""
import json

import numpy as np
from scipy.special import ndtri
from scipy.optimize import brentq
import torch

from Bounds import bvn_integral
from Cases import observed
from Fields import OUT
from Line import clear, bounds
from Rays import SCAN


def covariance(ell, length=500.):
    """Endpoint covariance of the same tapered finite lattice as the renderer."""
    step=.4995*ell
    centers=step*np.arange(-9,int(length/step)+10)
    x=(np.array([0.,length])[:,None]-centers)/ell
    z=np.clip(2.*(3.-abs(x)),0.,1.)
    w=.893243842*np.sqrt(step/ell)*np.exp(-x*x)*z*z*(3.-2.*z)
    return w@w.T


def grid(n=16):
    return np.zeros((n+1,n+1,n+1,8),'f')


def bridge(l,r,t):
    rho=brentq(lambda x:bvn_integral(l,r,x)-t,-1.,1.)
    alpha=.98
    assert abs(rho)<alpha
    sign=np.sign(rho)
    short=48.
    def kernel(ell):
        m=alpha*covariance(ell)
        m[0,1]*=sign
        m[1,0]*=sign
        return m+(1-alpha)*covariance(short)
    def residual(ell):
        m=kernel(ell)
        return m[0,1]/np.sqrt(m[0,0]*m[1,1])-rho
    ell=brentq(residual,100.,50000.)
    mu=ndtri([l,r])*np.sqrt(np.diag(kernel(ell)))
    u=grid()
    u[...,0]=4.75
    u[0,:,:,0],u[-1,:,:,0]=mu
    angle=np.arcsin(np.sqrt(alpha))
    u[...,1]=np.interp(np.arange(17),[0,4,12,16],[angle,angle,sign*angle,sign*angle])[:,None,None]
    u[...,2:5]=short**-2
    u[...,5:]=ell**-2
    return u,rho,ell


def component(p):
    # A rank-one common Gaussian approached by a single long lattice.
    u=grid()
    values=np.clip(ndtri(p),-5.,5.)
    u[...,0]=np.interp(np.arange(17),[0,8,16],values)[:,None,None]
    u[...,2:]=1./25000.**2
    return u


@torch.no_grad()
def evaluate(g,mode,seed,batch=16384,repeats=8):
    moments=[]
    grid=torch.from_numpy(g).cuda()
    lim=bounds(grid)
    rng=np.random.default_rng(seed)
    for pos,d in [(0,0),(250,0),(500,0),(0,250),(250,250),(0,500)]:
        rays=torch.tensor([[250.,250.,pos,0.,0.,1.,d,0.]],device='cuda').repeat(batch,1)
        values=torch.stack([clear(grid,rays,mode,int(rng.integers(2**32)),.25,lim).mean()
                            for _ in range(repeats)])
        moments.append(values.mean().item())
    return np.array(moments)


def main():
    void=~np.load(SCAN)['solid']
    neg=json.loads((OUT/'bounds.json').read_text())['positive']
    pos=dict(planes=[0,128,256],x=[437,453],y=[16,31])
    record={}
    for name,case in [('positive',pos),('negative',neg)]:
        y=observed(void,case).mean(1)[3:]
        g,rho,ell=bridge(*y)
        assert (rho>0)==(name=='positive')
        p=evaluate(g,2 if rho>0 else 3,4545)
        rectified=evaluate(g,4,4545)
        # For the analytic local-rate comparison give it the exact L,R and
        # an obstacle-free central cut as assumed by this construction.
        record[name]=dict(target=y.tolist(),implied_rho=rho,ell_over_length=ell/500.,
                          estimate=p[3:].tolist(),folded=rectified[3:].tolist(),
                          macro_given_marginals_and_open_middle=y[0]*y[1])
        print(name,record[name],flush=True)
        np.testing.assert_allclose(p[3:],y,atol=.003)
    cases=json.loads((OUT/'constructions.json').read_text())
    for name in ('128','control'):
        m=cases[name]
        a=m['mixing_weight']
        p,q=[evaluate(component(v),1,673+k) for k,v in enumerate(m['components'])]
        v=a*p+(1-a)*q
        np.testing.assert_allclose(v,m['analytic'],atol=.003)
        record[name]=dict(target=m['analytic'],estimate=v.tolist())
        print(name,v,flush=True)
    (OUT/'bridges.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
