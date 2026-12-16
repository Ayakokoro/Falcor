"""Per-point coefficient error of the unit-noise knot cache in real arithmetic.

Only complete knot intervals are tested. No birth constraints, no octree.
A Gaussian coefficient vector makes each pointwise RMS equal to the
Euclidean norm of the difference of the corresponding weight rows.
"""
import json
import numpy as np
from Fields import OUT


DELTA=.5
TAPS=np.arange(-10,12)*DELTA


def weight(t,ell):
    x=(t-TAPS)/ell
    v=np.clip(2.*(3.-abs(x)),0.,1.)
    window=v*v*(3.-2.*v)
    g=.893243842*np.sqrt(DELTA/ell)*np.exp(-x*x)
    f=g*window
    d=g*(-12.*np.sign(x)*v*(1.-v)-2.*x*window)
    return f,d/ell,(-.5*f-x*d)/ell


def profile(name,t):
    if name=="constant":
        return 1.+0.*t,0.*t
    if name=="ramp":
        return 1.+.50*t,0.*t+.5
    if name=="bend":
        return 1.+.50*np.minimum(t,DELTA-t),np.where(t<DELTA*.5,.50,-.50)
    raise ValueError(name)


def errors(name,sub,n=4096):
    h=DELTA/sub
    t=np.linspace(0.,DELTA,n+1)[:,None]
    u=np.minimum(sub-1,np.floor(t/h))
    left=h*u
    right=left+h
    ell,slope=profile(name,t)
    l,_=profile(name,left)
    r,_=profile(name,right)
    y,dy,yl=weight(t,ell)
    a,da,al=weight(left,l)
    b,db,bl=weight(right,r)
    # Cubic P in normalized coordinates. D = al + u*(bl-al).
    c0=a+(r-l)*al
    c1=h*da+(r-l)*(bl-al)
    c2=3.*(b-c0)-2.*c1-h*db
    c3=2.*(c0-b)+c1+h*db
    u=(t-left)/h
    D=al+u*(bl-al)
    value=c0+u*(c1+u*(c2+u*c3))+(ell-r)*D
    derivative=(c1+u*(2.*c2+3.*u*c3)+(ell-r)*(bl-al))/h+slope*D
    norm=lambda row: np.sqrt(np.sum(row*row,axis=1))
    rms=norm(y-value)
    drms=norm(dy+slope*yl-derivative)
    # At zero mean the radially symmetric Gaussian changes sign with
    # probability angle(w, w_hat)/pi. Use chords for near-equal rows.
    unit=y/norm(y)[:,None]
    unit_cached=value/norm(value)[:,None]
    changed=2.*np.arcsin(.5*norm(unit-unit_cached))/np.pi
    assert max(rms[::n//sub])<1.e-12 and max(drms[::n//sub])<1.e-12
    return dict(profile=name,subdivisions=sub,positions=n+1,
                value_rms_max=float(rms.max()),derivative_rms_max=float(drms.max()),
                zero_mean_sign_max=float(changed.max()),value_rms_average=float(np.sqrt(np.mean(rms*rms))),
                max_at=float(t[rms.argmax(),0]),max_gradient_at=float(t[drms.argmax(),0]))


if __name__=="__main__":
    data=[errors(name,s) for name in ("constant","ramp","bend") for s in (1,2)]
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"cache-error.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    for r in data:
        print(r["profile"],r["subdivisions"],*[round(r[k],7) for k in
              ("value_rms_max","derivative_rms_max","zero_mean_sign_max")])
