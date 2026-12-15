"""Small CPU regression test for the two-kernel visibility and normal estimators."""
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch as t

import DirectionalCanopy as dc
import FitJointNormal as joint
import FitVisibility as visibility


def field(path):
    shape = (13,)*3
    x = np.indices(shape, dtype=np.float32)[2]-6.
    for key, arr in dict(mean=-.24*.65*x, sigma=x*0+.24, ell=x*0+.32).items():
        arr.astype('<f4').tofile(path/(key+'.f32'))
    (path/'field.json').write_text(json.dumps(dict(shape=shape, voxel_size=1., min_ell=.32, spacing=.16)))
    one = dc.DirectionalCanopy(path, 2.)
    two = dc.DirectionalCanopy(path, 2., True)
    with t.no_grad():
        one.vol[:,2] = .44+.02*t.from_numpy(x)
        one.vol[:,3] = .79
        one.vol[:,4] = .31
        one.vol[:,5] = .06
        two.vol[:,:8].copy_(one.vol)
        two.vol[:,8:].copy_(one.vol[:,2:])
    return one,two


def generator():
    return t.Generator().manual_seed(74)


@t.no_grad()
def check_equal(one, two, rays):
    a,first = one.thresholds(rays, 2, generator())
    b,second = two.thresholds(rays, 2, generator())
    t.testing.assert_close(a, b, atol=1.e-5, rtol=1.e-5)
    S = t.special.ndtr(a.cummin(1).values)
    k,j = t.where(S[:,:-1]-S[:,1:] > .001)
    assert len(k) > 0
    z = -t.special.ndtri(.5*(S[k,j]+S[k,j+1]))
    n = t.randn(len(k),3,generator=generator())
    normals = [fn(k,j,z,n) for fn in (first,second)]
    t.testing.assert_close(*normals, atol=1.e-4, rtol=1.e-4)
    print('Equal kernels, records',len(k),'max threshold and normal errors',
          float((a-b).abs().max()),float((normals[0]-normals[1]).abs().max()))


@t.no_grad()
def check_distinct(two, rays):
    two.vol[:,8:11] = t.tensor([.08,.42,.29]).view(1,3,1,1,1)
    two.vol[:,11] = -.03
    a,_ = two.thresholds(rays,2,generator())
    # Reconstruct the unprojected coefficient matrices and interpolate directly.
    m,s,*packed = two.interpolate(two.vol,two.coords(rays))
    L = len(two.lattice)
    W = two.Pq.T.reshape(len(two.t),-1,L)+two.bq[...,None]/math.sqrt(L)
    def weights(q):
        low = t.bucketize(q,two.nodes[1:-1],right=True)
        f = (q-two.nodes[low])/(two.nodes[low+1]-two.nodes[low])
        i = t.arange(len(two.t))
        w = t.lerp(W[i,low], W[i,low+1], f[:,:,None])
        return t.nn.functional.normalize(w,dim=2)
    d = dc.quadratic(rays[:,3:6]).T[:,:,None]
    w1,w2 = [weights((q*d).sum(0)) for q in t.stack(packed).split(6)]
    A,D = (w1+w2)*.5,(w1-w2)*.5
    gram = lambda w: w @ w.transpose(1,2)
    t.testing.assert_close(gram(A)+gram(D), .5*(gram(w1)+gram(w2)), atol=1.e-6, rtol=1.e-6)
    assert D.abs().max() > .01
    rng = generator()
    xi,eta = [t.randn(len(rays)*2,L,generator=rng).reshape(len(rays),2,L) for _ in range(2)]
    z = (xi-xi.mean(2,keepdim=True)) @ A.transpose(1,2) + eta @ D.transpose(1,2)
    b = A.sum(2)[:,None]/math.sqrt(L)
    expected = t.cat([((m/s)[:,None]+sign*z)/b for sign in (1,-1)]).flatten(0,1)
    t.testing.assert_close(a, expected, atol=1.e-5, rtol=1.e-5)
    print('Different kernels, max projection error', float((a-expected).abs().max()))


def main():
    t.set_num_threads(2)
    dc.DEVICE = joint.DEVICE = visibility.DEVICE = 'cpu'
    rays = t.tensor([[6.1,6.2,6.4,1.,x,.21,0.,1.] for x in (-.5,.08,.33)])
    rays[:,3:6] = t.nn.functional.normalize(rays[:,3:6])
    with tempfile.TemporaryDirectory() as folder:
        one,two = field(Path(folder))
        check_equal(one,two,rays)
        check_distinct(two,rays)
        pred,_ = two.sample(rays,2,generator())
        response,_,_ = two.response(rays,joint.directions(12,0.),2,generator())
        for values in (pred,response):
            g, = t.autograd.grad(values.square().mean(),two.vol)
            norms = [float(block.norm()) for block in g[:,2:].split(6,dim=1)]
            assert t.isfinite(g).all() and min(norms)>0.
            print('Gradient norms',norms)


if __name__ == '__main__':
    main()
