"""A single-GP necessary condition using *only* contiguous survival and zero-length cuts."""
import json

import numpy as np
from scipy.optimize import brentq

from Bounds import HERE, OUT, bvn_integral, angles


def gap(v, eps):
    # T(i,j) and T(j,k) bound two latent angles from above. Inclusion
    # gives an upper bound on P(i and k clear), hence a lower angle bound.
    a,b,c,l,r,t = v
    a,b,c,l,r,t = a+eps,b+eps,c+eps,l-eps,r-eps,t+eps
    return angles(a,c,t+(a-l)+(c-r))-angles(a,b,l)-angles(b,c,r)


def check(v):
    """Conservative lower bound on the maximum error in these six probabilities."""
    def violation(e):
        a,b,c,l,r,t = v
        a,b,c,l,r,t = a+e,b+e,c+e,l-e,r-e,t+e
        def angle(p,q,pq):
            if pq >= min(p,q)-1.e-13: return 0.
            if pq <= max(0.,p+q-1.)+1.e-13: return np.pi
            return np.arccos(brentq(lambda x: bvn_integral(p,q,x)-pq,-1.,1.))
        return angle(a,c,t+(a-l)+(c-r))-angle(a,b,l)-angle(b,c,r)
    upper = (1.-max(v[:3]))*.999
    assert violation(0.)>0
    e = upper if violation(upper)>0 else brentq(violation,0.,upper)
    eps = np.floor(e*1.e6-1)/1.e6
    assert eps>0 and violation(eps)>0
    return dict(prob=v.tolist(),minimax_lower=eps,angular_gap=violation(eps))


def search(s):
    """Look for exact containments A=>L and C=>R. This search targets examples,
    not their population prevalence. Restrict plane offsets to a fixed list.
    """
    n = 32
    bounds = np.ceil(np.arange(n+1)*500/n-.5).astype(int)
    void = np.zeros((500, n, n, 16, 16), bool)
    for i,(y,yy) in enumerate(zip(bounds,bounds[1:])):
        for j,(x,xx) in enumerate(zip(bounds,bounds[1:])):
            void[:,i,j,:yy-y,:xx-x] = ~s[:,y:yy,x:xx]
    packed = np.packbits(void.reshape(500,-1,256),axis=-1).view('<u8')
    counts = lambda data: np.bitwise_count(data).sum(-1,dtype=np.int16)
    p = counts(packed)
    size = np.outer(np.diff(bounds),np.diff(bounds)).ravel()
    best = {}
    lags = (16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,224)
    # Any endpoint in the void implies the whole half is clear iff all of
    # its void bits survive the intersection over this half.
    masks = {}
    m = packed.copy()
    for d in range(1,max(lags)+1):
        m = m[:-1] & packed[d:]
        if d in lags:
            masks[d] = counts(m)
    for a in lags:
        for c in lags:
            if a+c<64: continue
            left, right = masks[a][:-c],masks[c][a:]
            i,fp = np.nonzero((p[:500-a-c]==left)&(p[a+c:]==right)&(left>0)&(right>0)
                               &(p[a:-c]<size))
            j,k = i+a,i+a+c
            t = counts(packed[i,fp]&packed[k,fp])
            good = t < np.minimum(left[i,fp],right[i,fp])
            if not good.any(): continue
            i,j,k,fp,t = [v[good] for v in (i,j,k,fp,t)]
            v = np.stack([p[i,fp],p[j,fp],p[k,fp],left[i,fp],right[i,fp],t])/size[fp]
            lo = np.zeros(len(t))
            hi = (1.-v[:3].max(0))*.999
            for _ in range(16):
                mid = (lo+hi)/2
                test = gap(v,mid)>0
                lo,hi = np.where(test,mid,lo),np.where(test,hi,mid)
            u = lo.argmax()
            y,x = divmod(fp[u],n)
            for minimum in (64,96,128,160,192,224,256):
                if a+c>=minimum and lo[u]>best.get(minimum,{}).get('minimax_lower',2.e-6):
                    best[minimum] = dict(planes=[int(h[u]) for h in (i,j,k)],
                                         x=bounds[x:x+2].tolist(), y=bounds[y:y+2].tolist(),
                                         **check(v[:,u]))
    return best


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s = np.load(HERE.parent/'Poplar-500.npz')['solid']
    cases = search(s)
    controls = {}
    for b in (.5,.8):
        controls[str(b)] = check(np.array([b/2,b,b/2,b/2,b/2,0.]))
    print(json.dumps(dict(scan=cases,control=controls),indent=1))
    (OUT/'intervals.json').write_text(json.dumps(dict(scan=cases,control=controls),indent=2))


if __name__=='__main__':
    main()
