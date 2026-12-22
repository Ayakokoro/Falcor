"""Reconstruct aligned CT windows and verify constructive single-GP and mixture witnesses."""
import json

import numpy as np
from scipy.special import ndtri
from scipy.optimize import brentq

from Bounds import OUT, bvn_integral
from Rays import SCAN


def observed(void,case):
    i,j,k=case['planes']
    rect=case.get('footprint',case)
    ys,xs=(slice(*rect[q]) for q in ('y','x'))
    rays=void[:,ys,xs].reshape(len(void),-1)
    a,b,c=rays[[i,j,k]]
    l=rays[i:j+1].all(0)
    r=rays[j:k+1].all(0)
    t=rays[i:k+1].all(0)
    np.testing.assert_array_equal(t,l&r)
    return np.stack((a,b,c,l,r,t))


def table(a,b,c):
    # Cubic smoothstep between consecutive Gaussian knots is a convex
    # interpolation. A segment stays clear exactly when its two ends do.
    return np.stack((a,b,c,a&b,b&c,a&b&c)).mean(1)


def signed(case,void,rng,count):
    y=observed(void,case)
    l,r,t=y[3:].mean(1)
    np.testing.assert_allclose([l,r,t],[case['prob'][i] for i in ('left','right','both')])
    rho=brentq(lambda x:bvn_integral(l,r,x)-t,-1.,1.)
    x,z=rng.normal(size=(2,count))
    a=ndtri(l)-x>0
    b=np.ones_like(a)
    c=ndtri(r)-rho*x-np.sqrt(1-rho*rho)*z>0
    empirical=table(a,b,c)[3:]
    assert abs(empirical-[l,r,t]).max()<.0015 and -1.<rho<0.
    # With L and R allowed to move, independence at L-e and R-e meets
    # the nonnegative-covariance lower bound for this three-number target.
    e=case['positive_minimax_lower']
    np.testing.assert_allclose((l-e)*(r-e),t+e,rtol=1e-11)
    return dict(rho=rho,analytic=[l,r,t],mc=empirical.tolist(),independent_minimax=[l-e,r-e,t+e])


def mixture(v,rng,count):
    """A constructive two-GP fit with the class shared for both halves.

    Class one has A and B certain. In class zero A is impossible, while C
    is a subset of B using two thresholds of the same normal draw.
    """
    a,b,c,l,r,t=np.asarray(v)
    assert l==a and r==c
    p,q,h=t/a,(b-a)/(1.-a),(c-t)/(1.-a)
    assert 0<=p<=1 and 0<=h<=q<=1
    analytical=np.array([a,a+(1-a)*q,a*p+(1-a)*h,a,a*p+(1-a)*h,a*p])
    np.testing.assert_allclose(analytical,v,atol=1.e-12)
    cls=rng.random(count)<a
    z=rng.normal(size=count)
    aa=cls
    bb=cls|(z<ndtri(q))
    cc=np.where(cls,z<ndtri(p),z<ndtri(h))
    mc=table(aa,bb,cc)
    assert np.max(abs(mc-v))<.0015
    return dict(mixing_weight=a,components=[[1.,1.,p],[0.,q,h]],analytic=analytical.tolist(),mc=mc.tolist(),
                forced_joint=min(a,c),gap=min(a,c)-t)


def main():
    rng=np.random.default_rng(9621)
    count=2**21
    v=~np.load(SCAN)['solid']
    bound=json.loads((OUT/'bounds.json').read_text())
    intervals=json.loads((OUT/'intervals.json').read_text())
    record=dict(count=count,signed=signed(bound['positive'],v,rng,count))
    for which in ('64','128','256'):
        case=intervals['scan'][which]
        obs=observed(v,case)
        np.testing.assert_allclose(obs.mean(1),case['prob'])
        assert np.array_equal(obs[0],obs[3]) and np.array_equal(obs[2],obs[4])
        record[which]=mixture(case['prob'],rng,count)
    record['control']=mixture(intervals['control']['0.8']['prob'],rng,count)
    # The two-point endpoint test uses extra nonlocal observations. Recover
    # the entire empirical sign distribution with a finite mixture.
    case=bound['fiber']
    obs=observed(v,case)
    a,b,c=obs[:3]
    expected=[case['prob'][k] for k in ('A','B','C','AB','BC','AC','ABC')]
    np.testing.assert_allclose(np.stack([a,b,c,a&b,b&c,a&c,a&b&c]).mean(1),expected)
    patterns,n=np.unique(obs[:5].T,return_counts=True,axis=0)
    record['cuts']=dict(patterns=patterns.astype(int).tolist(),weights=(n/n.sum()).tolist())
    (OUT/'constructions.json').write_text(json.dumps(record,indent=2))
    for k in ('signed','128','control'):
        print(k,record[k])


if __name__=='__main__':
    main()
