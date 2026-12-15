"""CPU checks for joint first-hit GP mixture training, including weight gradients."""
import math
from pathlib import Path
import tempfile

import torch as t

import DirectionalCanopy as dc
import FitJointNormal as joint
import FitVisibility as visibility
from CheckKernelPair import field, generator
from MixtureCanopy import MixtureCanopy


def check(root,rays,mode):
    mix = MixtureCanopy(root,2.,mode)
    first,second = mix.components
    change = t.zeros((16,mix.count))
    change[2:5] = t.tensor([-.38,-.18,-.27])[:,None]
    change[10:13] = t.tensor([-.78,-.28,-.65])[:,None]
    change[8],change[9] = .28,-.15
    if mode=='full':
        mix.logit.data.fill_(math.log(.35/.65))
    mix.project(change)
    update = change.requires_grad_()
    values = mix.params(update)
    mix.write(values)
    assert t.equal(values[0],values[8]) == (mode=='shared')
    assert t.equal(values[1],values[9]) == (mode!='full')
    queries = joint.directions(12,0.)
    def observe(model):
        pred,y = model.sample(rays,4,generator())
        joint_obs,mass,start = model.response(rays,queries,4,generator(),paired=True,return_mass=True)
        return pred,joint_obs,mass,start
    with t.no_grad():
        a,b = [observe(model) for model in (first,second)]
    pred = observe(mix)
    p = mix.probability.detach()
    for x,v,w in zip(pred,a,b):
        t.testing.assert_close(x,p*v+(1-p)*w)
    t.testing.assert_close(pred[1].mean(1)/pred[2].mean(1,keepdim=True),
                           (p*a[1]+(1-p)*b[1]).mean(1)/(p*a[2]+(1-p)*b[2]).mean(1,keepdim=True))
    # The mixture gradient with respect to the scalar logit has a closed form.
    loss = sum(x.square().mean() for x in pred[:3])
    expect = p*(1-p)*sum((2*x.detach()*(v-w)).mean() for x,v,w in zip(pred[:3],a,b))
    adj = t.zeros_like(values)
    mix.accumulate(loss,adj,1.)
    if mode=='full':
        t.testing.assert_close(mix.logit.grad,expect,atol=1.e-6,rtol=2.e-5)
        assert abs(float(expect)) > 1.e-5
    (adj*values).sum().backward()
    assert update.grad.isfinite().all()
    assert all(update.grad[i:i+6].norm() > 0 for i in (2,10))
    assert bool(update.grad[8].norm()) == (mode!='shared')
    assert bool(update.grad[9].norm()) == (mode=='full')
    folder = root/mode
    mix.export(folder,change)
    fresh = MixtureCanopy(root,2.,mode)
    fresh.write(fresh.params(fresh.warm_start(folder)))
    for m,n in zip(mix.components,fresh.components):
        t.testing.assert_close(m.vol,n.vol)
    t.testing.assert_close(mix.probability,fresh.probability)
    # Swapping components and complementing the weight leaves predictions unchanged.
    fresh.components = fresh.components[::-1]
    with t.no_grad():
        fresh.logit.neg_()
        for x,y in zip(observe(fresh),pred):
            t.testing.assert_close(x,y)
    print(mode, 'OK. First weight',float(p),'tensor gradient norms',
          float(update.grad[2:8].norm()), float(update.grad[10:].norm()))


def main():
    t.set_num_threads(2)
    dc.DEVICE = joint.DEVICE = visibility.DEVICE = 'cpu'
    rays = t.tensor([[6.1,6.2,6.4,1.,x,.21,0.,1.] for x in (-.5,.08,.33)])
    rays[:,3:6] = t.nn.functional.normalize(rays[:,3:6])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        field(root)
        for mode in ('shared','means','full'):
            check(root,rays,mode)


if __name__=='__main__':
    main()
