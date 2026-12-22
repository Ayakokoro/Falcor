"""Necessary conditions on *one common coarse ray law*, given a translated CT footprint.

Counts are finite-population probabilities. No independence of adjacent scan samples
is needed. The point-pair test uses extra data beyond contiguous line survival.
"""
from pathlib import Path
import csv, json
import numpy as np
from scipy.special import ndtr, ndtri, owens_t
from scipy.integrate import quad
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / 'build/Poplar/LongRange'
NAMES = ('A','B','C','AB','BC','AC','ABC','left','right','both')
PAIR = np.array([[0,1],[1,2],[0,2]])


def bvn(p, q, r):
    """Standard bivariate Gaussian CDF at marginal quantiles p and q."""
    a, b = ndtri(p), ndtri(q)
    # An argument at precisely the median can otherwise cause 0/0 in Owen's formula.
    a, b = np.where(a == 0, 1.e-15, a), np.where(b == 0, 1.e-15, b)
    den = np.sqrt(np.maximum(1.-r*r, 1.e-30))
    return ((p+q)*.5 - owens_t(a, (b/a-r)/den) - owens_t(b, (a/b-r)/den)
            - .5*(a*b < 0))


def angles(p, q, pq, iterations=28):
    lo, hi = -np.ones_like(p), np.ones_like(p)
    for _ in range(iterations):
        r = (lo+hi)/2.
        smaller = bvn(p,q,r) < pq
        lo = np.where(smaller, r, lo)
        hi = np.where(smaller, hi, r)
    r = np.where(pq <= np.maximum(p+q-1,0.)+1.e-13, -1.,
                 np.where(pq >= np.minimum(p,q)-1.e-13, 1., (lo+hi)/2.))
    return np.arccos(r)


def violation(probs, tol):
    # Allow every measured probability to move independently by tol. Widen
    # the angle intervals before testing all triangle inequalities.
    p, q = probs[PAIR[:,0]], probs[PAIR[:,1]]
    pq = probs[3:6]
    if np.isscalar(tol) and tol == 0:
        lo = hi = angles(p,q,pq)
    else:
        lo = angles(p-tol,q-tol,pq+tol)
        hi = angles(p+tol,q+tol,pq-tol)
    return np.maximum((lo+hi).max(axis=0)-hi.sum(axis=0),lo.sum(axis=0)-2*np.pi)


def bvn_integral(p, q, rho):
    if rho <= -1.: return max(0.,p+q-1.)
    if rho >= 1.: return min(p,q)
    a,b = ndtri([p,q])
    # Plackett identity in angle coordinates, independently of Owen's T.
    def f(t):
        return np.exp(-.5*((a-b)**2/(2*(1-np.sin(t)))+(a+b)**2/(2*(1+np.sin(t)))))
    return p*q+quad(f,0.,np.arcsin(rho),epsabs=1e-12)[0]/(2*np.pi)


def certificate(row):
    """An independent 1-D integration checks the strongest PSD witness."""
    a = np.array([row['prob'][key] for key in NAMES])
    def limits(e):
        def angle(pair, shift):
            i,j = PAIR[pair]
            p,q,r = a[i]+shift,a[j]+shift,a[3+pair]-shift
            if r <= max(p+q-1.,0.)+1.e-12: return np.pi
            if r >= min(p,q)-1.e-12: return 0.
            return np.arccos(brentq(lambda c:bvn_integral(p,q,c)-r,-1.,1.))
        return np.array([[angle(k, sign*e) for k in range(3)] for sign in (-1,1)])
    def delta(e):
        lo, hi = limits(e)
        return max((lo+hi).max()-hi.sum(),lo.sum()-2*np.pi)
    alpha = limits(0)[0]
    c = np.cos(alpha)
    mat = np.eye(3)
    mat[PAIR[:,0],PAIR[:,1]] = c
    mat[PAIR[:,1],PAIR[:,0]] = c
    hi = min(a[:3].min(), 1.-a[:3].max())*.999
    e = hi if delta(hi)>0 else brentq(delta, 0., hi)
    safe = np.floor(1e5*e-1)/1e5
    assert safe > 0 and delta(safe)>0
    return dict(implied_rho=c.tolist(), eig=np.linalg.eigvalsh(mat).tolist(),
                tolerance=safe, angle_bounds=limits(safe).tolist(), angular_gap=delta(safe))


def moments(s, axis, lags):
    """Co-located A,B,C and both half intervals, using exactly the same transverse offsets."""
    solid = np.ascontiguousarray(np.moveaxis(s,2-axis,0))
    n = len(solid)
    sums = np.cumsum(solid,axis=0,dtype=np.int16)
    for d in lags:
        for i in range(0,n-2*d,25):
            j,k=i+d,i+2*d
            a,b,c=~solid[i],~solid[j],~solid[k]
            l=sums[j]==(sums[i-1] if i else 0)
            r=sums[k]==sums[j-1]
            yield (i,j,k),np.stack((a,b,c,a&b,b&c,a&c,a&b&c,l,r,l&r))


def extract(s, levels=(8,16,32), lags=(32,64,128,200)):
    bins = {n:np.ceil(np.arange(n+1)*500/n-.5).astype(int) for n in levels}
    rows = {}
    for axis in range(3):
        for (i,j,k),events in moments(s,axis,lags):
            for n in levels:
                if k-i < 500/n: continue
                start=bins[n][:-1]
                count=np.add.reduceat(np.add.reduceat(events,start,axis=-2),start,axis=-1)
                size=np.diff(bins[n])
                probs=count/(size[:,None]*size[None,:])
                rows.setdefault((axis,n,j-i),[]).append((i,probs.reshape(len(events),-1)))
    return bins, rows


def witness(y,axis,n,d,bins,starts,idx):
    u,v=divmod(int(idx),n*n)
    row,col=divmod(v,n)
    x=starts[u]
    axes=['zy','zx','yx'][axis]
    return dict(axis='XYZ'[axis],level=n,planes=[x,x+d,x+2*d],
                footprint={a:bins[n][j:j+2].tolist() for a,j in zip(axes,(row,col))},
                prob=dict(zip(NAMES,y[:,idx].tolist())))


def positive_certificate(row, out):
    p=row['prob']
    l,r,t=[p[k] for k in ('left','right','both')]
    e=.5*(1+l+r-np.sqrt((1+l+r)**2-4*(l*r-t)))
    # Let U=Phi(Z). Left requires U<=l. Right requires l-t<=U<=l-t+r.
    # All other knots are deterministic +1. Smoothstep between knots preserves signs.
    assert 0<l-t<1 and l-t+r<=1+1.e-12
    q=ndtri([l,l-t,min(1.,l-t+r)])
    z=np.random.default_rng(8743).normal(size=2**21)
    left=z<=q[0]
    right=(z>=q[1])&(z<=q[2])
    est=np.array([left.mean(),right.mean(),(left&right).mean()])
    assert np.max(abs(est-[l,r,t])) < .0016
    return dict(positive_minimax_lower=e,rank1_quantiles=q.tolist(),signed_mc=est.tolist())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s=np.load(HERE.parent/'Poplar-500.npz')['solid']
    bins, observations=extract(s)
    summary=[]
    for (axis,n,d),values in observations.items():
        y=np.hstack([a for i,a in values])
        starts=[i for i,_ in values]
        # Only interior single-position probabilities for the copula test.
        ids=np.flatnonzero(((y[:3]>.02)&(y[:3]<.98)).all(axis=0))
        v=violation(y[:,ids],0)
        bad=ids[v>1.e-3]  # tolerance far above angular inversion roundoff
        gap=y[7]*y[8]-y[9]
        w=witness(y,axis,n,d,bins,starts,gap.argmax())
        summary.append(dict(axis='XYZ'[axis],level=n,half_length=d,groups=len(gap),
                        neg=int((gap>1.e-5).sum()),gap_2pp=int((gap>.02).sum()),
                        gap_5pp=int((gap>.05).sum()),max_gap=float(gap.max()),
                        nondegenerate=len(ids),non_psd=len(bad)))
        if axis==2 and d>=128:
            slot=summary[-1]
            print(slot, flush=True)
        if len(bad):
            vals=y[:,bad]
            lo=np.zeros(len(bad))
            hi=np.minimum(vals[:3].min(axis=0),1.-vals[:3].max(axis=0))*.999
            for _ in range(12):
                mid=(lo+hi)*.5
                test=violation(vals,mid)>1.e-3
                lo=np.where(test,mid,lo)
                hi=np.where(test,hi,mid)
            summary[-1]['max_eps']=float(lo.max())
            summary[-1]['psd_witness']=witness(y,axis,n,d,bins,starts,bad[lo.argmax()])
        summary[-1]['positive_witness']=w
    with (OUT/'bound_groups.csv').open('w',newline='') as f:
        keys=list(k for k in summary[0] if 'witness' not in k and k!='max_eps')+['max_eps']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summary)
    long=[r for r in summary if r['axis']=='Z' and r['half_length']>=128]
    selected=max(long,key=lambda r:r['max_gap'])['positive_witness']
    selected.update(positive_certificate(selected,OUT))
    evidence={'positive':selected}
    for label,sub in [('all',summary),('fiber',long)]:
        choices=[r for r in sub if r.get('max_eps',0)>0]
        if choices:
            chosen=max(choices,key=lambda r:r['max_eps'])['psd_witness']
            chosen.update(certificate(chosen))
            evidence[label]=chosen
    print(json.dumps(evidence,indent=1))
    (OUT/'bounds.json').write_text(json.dumps(evidence, indent=2))


if __name__=='__main__':
    main()
