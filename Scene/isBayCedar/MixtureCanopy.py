"""Analytically marginalize a categorical choice of 1D directional GPIS.

A component spans the full chord, including both halves. The two estimators
share random numbers to reduce the variance of their difference. No field
values, thresholds, normalized normals or conditional ratios are averaged.
"""
import copy
import json

import numpy as np
import torch as t

from DirectionalCanopy import DirectionalCanopy


class MixtureCanopy:
    def __init__(self, base, max_ell=2., mode='shared'):
        if mode not in ('shared','means','full'):
            raise ValueError(mode)
        one = DirectionalCanopy(base,max_ell)
        two = copy.copy(one)  # Reuse the read-only convolution tables.
        two.vol = one.vol.detach().clone().requires_grad_()
        self.components = one,two
        self.mode = mode
        self.logit = one.vol.new_zeros((), requires_grad=mode=='full')
        # The established wood mask and outside-start test use the reference field.
        self.vol = one.vol
        self.wood, self.count, self.index = one.wood, one.count, one.index
        self.coords, self.interpolate = one.coords, one.interpolate
        self.norm = one.norm

    @property
    def probability(self):
        return self.logit.sigmoid()

    def warm_start(self, folder):
        first,second = self.components
        a = first.warm_start(folder)
        path = folder/'mixture.json'
        if not path.exists():
            if (folder/'precision2.f32').exists():
                raise ValueError('An additive kernel pair is not a categorical mixture')
            with t.no_grad():
                self.logit.zero_()
            return a.repeat(2,1)
        meta = json.loads(path.read_text())
        if meta['mode']!=self.mode or meta['version']!=1:
            raise ValueError('Incorrect mixture mode or version')
        def read(key,n=1):
            x = np.memmap(folder/(key+'2.f32'),mode='r',dtype='<f4').reshape(-1,n)[self.index]
            return t.as_tensor(x.T,device=self.vol.device)
        mu = a[0:1] if self.mode=='shared' else read('mean')/second.s0-second.u0
        sig = a[1:2] if self.mode!='full' else (read('sigma')/second.s0).log()
        q = read('precision',6)*second.ell**2-second.identity
        prob = meta['probability_first']
        if not 0. < prob < 1.:
            raise ValueError('Invalid probability in mixture.json')
        with t.no_grad():
            self.logit.fill_(np.log(prob/(1.-prob)))
        return t.cat((a,mu,sig,q))

    def params(self,update):
        a,b = update.chunk(2)
        mu = a[:1] if self.mode=='shared' else b[:1]
        sd = a[1:2] if self.mode!='full' else b[1:2]
        return t.cat((self.components[0].params(a),
                      self.components[1].params(t.cat((mu,sd,b[2:])))))

    def write(self,values):
        for f,v in zip(self.components,values.chunk(2)):
            f.write(v)

    @t.no_grad()
    def initialize(self,path):
        data = np.load(path,allow_pickle=False)
        if data.shape!=(self.count,2,6) or not np.isfinite(data).all():
            raise ValueError('Expected two normalized precision matrices per active node')
        x = self.vol.new_zeros((16,self.count))
        for i,(f,block) in enumerate(zip(self.components,x.chunk(2))):
            block[2:] = t.from_numpy(data[:,i,:].T).to(x.device)-f.identity
            f.project(block)
        return x

    def prior(self,delta):
        a,b = delta.chunk(2)
        def cost(k,shared):
            return a[k].square().mean() if shared else .5*(a[k].square()+b[k].square()).mean()
        return (.012*cost(0,self.mode=='shared')+.024*cost(1,self.mode!='full')
                +.001*(a[2:].square()+b[2:].square()).sum()/self.count)

    @t.no_grad()
    def project(self,delta):
        for f,block in zip(self.components,delta.chunk(2)):
            block[0].clamp_(-.65,.65)
            block[1].clamp_(-.33,.33)
            f.project(block)

    def accumulate(self,loss,adjoint,scale):
        variables = [f.vol for f in self.components]
        if self.logit.requires_grad:
            variables.append(self.logit)
        grads = t.autograd.grad(loss,variables)
        for f,g,dst in zip(self.components,grads,adjoint.chunk(2)):
            dst.add_(g.view(8,-1)[:,f.active],alpha=scale)
        if self.logit.requires_grad:
            if self.logit.grad is None:
                self.logit.grad = t.zeros_like(self.logit)
            self.logit.grad.add_(grads[-1],alpha=scale)

    def sample(self,rays,pairs,rng):
        first,second = self.components
        state = rng.get_state()
        a,y = first.sample(rays,pairs,rng)
        rng.set_state(state)
        b,_ = second.sample(rays,pairs,rng)
        return t.lerp(b,a,self.probability),y

    def response(self,rays,probes,pairs,rng,paired=False,return_mass=False):
        # Key transverse and quantile draws by interval even during fitting.
        # Otherwise record-minimum sets of different sizes shift the streams.
        state = rng.get_state()
        one,two = self.components
        a = one.response(rays,probes,pairs,rng,paired=True,return_mass=return_mass)
        rng.set_state(state)
        b = two.response(rays,probes,pairs,rng,paired=True,return_mass=return_mass)
        p = self.probability
        return tuple(t.lerp(y,x,p) for x,y in zip(a,b))

    @t.no_grad()
    def export(self,folder,update):
        one,two = self.components
        one.export(folder,update[:8])
        self.write(self.params(update))
        vol = two.vol[0]
        for i,name in enumerate(('mean','sigma')):
            if self.mode=='shared' or (i==1 and self.mode!='full'):
                continue
            # Preserve the exact original wood and vacuum samples.
            data = np.fromfile(two.base/(name+'.f32'),dtype='<f4')
            data[self.index] = vol[i].flatten()[two.active].cpu().numpy()*two.s0
            data.tofile(folder/(name+'2.f32'))
        (vol[2:].movedim(0,-1).cpu().numpy()/two.ell**2).tofile(folder/'precision2.f32')
        meta = dict(version=1,mode=self.mode,probability_first=float(self.probability))
        (folder/'mixture.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
