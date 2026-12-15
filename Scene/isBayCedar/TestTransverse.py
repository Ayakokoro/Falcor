"""Compare transverse laws using common 1D interval masses, cubic roots and slopes.

The last three ablations see the test-ray normal only to probe capacity.
They never enter the sidecar, training, or D3D12 rendering.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch as t

from BakeTransverse import DEFAULT, ROOT, read_axes
from FitJointNormal import DEVICE, JointCanopy, generator, normal_data, probes_for_test
from FitVisibility import load_chords, score
from MixtureCanopy import MixtureCanopy
from TestJointNormal import NORMAL_BATCH, NORMAL_SEED, PAIRS, VIS_BATCH, paired_delta, visibility


MODELS = ('baseline','mean','recenter','unit','keep','moment','projected','flat','best','oracle_cap','oracle')
METRICS = ('lambert_mse','sun_mse','conditional_mse','supported_mse')


def dot(a,b):
    return (a*b).sum(-1)


def condition(M,d,s,z,drift):
    """Compare original and zero drift with the same covariance and random draw."""
    qd = (M*d[:,None]).sum(2)
    gain = qd/dot(qd,d)[:,None]
    # M has an isotropic floor. Use explicit pivots to avoid host synchronization.
    x = M[:,0,0].sqrt()
    a,b = M[:,1,0]/x,M[:,2,0]/x
    y = (M[:,1,1]-a*a).sqrt()
    c = (M[:,2,1]-a*b)/y
    h = (M[:,2,2]-b*b-c*c).sqrt()
    i,j,k = z.unbind(1)
    raw = t.stack((x*i,a*i+y*j,b*i+c*j+h*k),1)
    raw = raw + gain*(s-dot(raw,d))[:,None]
    return raw+drift-gain*dot(drift,d)[:,None],raw


def lift(a,d,s,cap):
    """Scale the transverse part of an unoriented axis, then fix roundoff."""
    cos = dot(a,d)
    factor = s*cos.sign()/cos.abs().clamp_min(cap)
    g = s[:,None]*d + factor[:,None]*(a-cos[:,None]*d)
    return g+(s-dot(g,d))[:,None]*d


class Completion:
    def __init__(self,field,path):
        records = read_axes(path,field.shape)
        self.lookup = t.zeros(int(np.prod(field.shape)),device=DEVICE,dtype=t.int32)
        self.lookup[t.as_tensor(records['node'].astype(np.int64),device=DEVICE)] = t.arange(
            1,len(records)+1,dtype=t.int32,device=DEVICE)
        self.axes = t.zeros(len(records)+1,2,4,device=DEVICE)
        self.axes[1:] = t.as_tensor(records['axes'].copy(),device=DEVICE)
        self.field = field
        self.eye = t.eye(3,device=DEVICE)
        self.max_error = t.zeros(len(MODELS),device=DEVICE)
        self.sums = t.zeros(9,dtype=t.float64,device=DEVICE)
        self.count = 0

    def gather(self,pos):
        f = self.field
        p = pos.clamp(min=0).minimum(f.limit)
        cell = p.long().minimum(f.limit-1)
        frac = (p-cell)[:,None]
        corners = (cell*f.stride).sum(1,keepdim=True)+f.steps
        weights = t.where(f.offset.bool(),frac,1-frac).prod(2)
        a = self.axes[self.lookup[corners]]
        return a[:,:,:,:3].flatten(1,2),(weights[:,:,None]*a[:,:,:,3]).flatten(1,2)

    def apply(self,jet,z,uniform,truth,mass):
        pos,d,s,center,raw,gain,trace,drift = jet
        axes,w = self.gather(pos)
        L = w.sum(1)
        valid = (L>=1.e-4)&(s.abs()>=1.e-6)
        observed = dot(truth,truth)>.5
        use_oracle = observed & (s.abs()>=1.e-6)
        def fallback(g,ok):
            return t.where(ok[:,None],g,raw)
        noise = raw-center
        recenter = s[:,None]*gain
        gradients = [raw,center,recenter+noise,
                     recenter+noise/trace.clamp_min(1.e-12).sqrt()[:,None]]
        M = t.bmm(axes.transpose(1,2),w[:,:,None]*axes)/L.clamp_min(1.e-4)[:,None,None]
        for g in condition(.95*M+(.05/3)*self.eye,d,s,z,drift):
            gradients.append(fallback(g,valid))
        cos = dot(axes,d[:,None])
        row = t.arange(len(s),device=DEVICE)
        def draw(weights):
            # A common independent uniform makes the two choice rules comparable.
            cdf = weights.cumsum(1)
            total = cdf[:,-1]
            threshold = t.minimum(uniform*total,t.nextafter(total,t.zeros_like(total)))
            slot = (cdf<=threshold[:,None]).sum(1).clamp_max(15)
            a = axes[row,slot]
            return fallback(lift(a,d,s,.05),valid & (total>=1.e-6)),dot(a,d).abs()<.05
        projected,cp = draw(w*cos.abs())
        flat,cf = draw(w)
        gradients.extend((projected,flat))

        # Choose the most accurate *realized* capped normal among local axes.
        # This diagnostic uses test labels, as do the last two lifts.
        candidate = lift(axes.flatten(0,1),d.repeat_interleave(16,0),s.repeat_interleave(16),.05)
        facing = JointCanopy.orient(candidate,d.repeat_interleave(16,0)).view(-1,16,3)
        alignment = dot(facing,truth[:,None]).masked_fill(w<=1.e-6,-2.)
        best = candidate.view(-1,16,3)[row,alignment.argmax(1)]
        gradients.append(fallback(best,valid & observed))
        incidence = dot(d,truth).abs()
        gradients.append(fallback(lift(truth,d,s,.05),use_oracle))
        gradients.append(fallback(lift(truth,d,s,1.e-6),use_oracle & (incidence>=1.e-6)))
        g = t.stack(gradients)
        error = (dot(g,d)-s).abs()/(1.+g.norm(dim=-1))
        self.max_error = t.maximum(self.max_error,error.amax(1))
        self.count += len(s)
        flags = t.stack((t.ones_like(valid),~valid,cp&valid,cf&valid,observed,
                         use_oracle&(incidence<.05),observed&(~use_oracle|(incidence<1.e-6)),
                         observed&valid,s>=0))
        self.sums += (mass*flags).sum(1,dtype=t.float64)
        return JointCanopy.orient(g.flatten(0,1),d.repeat(len(g),1)).view_as(g)

    def summary(self):
        a,b,c,d,e,f,g,h,i = self.sums.cpu().tolist()
        errors = self.max_error.cpu().tolist()
        if max(errors)>5.e-6 or not np.isfinite(errors).all():
            raise ValueError(f'Axial derivative changed: {errors}')
        return dict(intervals=self.count,max_axial_error=dict(zip(MODELS,errors)),
                    fallback=b/a,projected_capped=c/(a-b),flat_capped=d/(a-b),
                    oracle_capped=f/e,oracle_fallback=g/e,best_supported=h/e,nonnegative_slope=i/a)


def integrate(f,rays,target,completion,probes,seed):
    # Reproduce JointCanopy.response's antithetic interval quadrature and random
    # numbers exactly. One cubic jet per event is shared across all ablations.
    rng = generator(seed)
    x,reconstruct = f.thresholds(rays,PAIRS,rng,return_jet=True)
    survival = t.special.ndtr(x.cummin(1).values)
    prob = survival[:,:-1]-survival[:,1:]
    k,j = t.where(prob>1.e-6)
    mass = prob[k,j]
    u = t.rand(prob.shape,device=DEVICE,generator=rng)[k,j]
    z = t.randn(*prob.shape,3,device=DEVICE,generator=rng)[k,j]
    uniform = t.rand(prob.shape,device=DEVICE,generator=rng)[k,j]
    Z = -t.special.ndtri((survival[k,j+1]+mass*u).clamp(6.e-8,1.-6.e-8))
    jet = reconstruct(k,j,Z,z)
    n = completion.apply(jet,z,uniform,target[(k//PAIRS)%len(rays)],mass)
    values = (n@probes.T).relu_().mul_(mass[None,:,None])
    result = values.new_zeros(len(MODELS),len(x),len(probes)).index_add_(1,k,values)
    p = mass.new_zeros(len(x)).index_add_(0,k,mass)
    return result.view(len(MODELS),2,len(rays),PAIRS,-1).mean(1),p.view(2,len(rays),PAIRS).mean(0)


def measure(samples,mass,truth,probes):
    target = (truth@probes.T).relu()
    e = score(samples.flatten(0,1),target.repeat(len(samples),1)).view(len(samples),len(truth),-1)
    p = mass.mean(1)
    c = samples[:,:,:,:-1].mean(2)/p.clamp_min(1.e-8)[None,:,None]
    err = (c-target[None,:,:-1]).square().mean(2)
    return t.stack((e[:,:,:-1].mean(2),e[:,:,-1],err),dim=2),p


@t.no_grad()
def run(work,limit):
    t.set_num_threads(4)
    start = perf_counter()
    base = ROOT/'visibility-fit-196'
    data = ROOT/'joint-normal-196'
    mixture = MixtureCanopy(base/'base',2.,'shared')
    mixture.write(mixture.params(mixture.warm_start(base/'full/fitted')))
    rays,a,b = load_chords(data/'test.f32',mixture,VIS_BATCH)
    ids = t.cat((a,b)).sort().values
    truth,outside = normal_data(mixture,data/'test-normals.f32',rays,ids,VIS_BATCH)
    mixture.write(mixture.params(mixture.warm_start(ROOT/'mixture-196/shared/fitted')))
    if mixture.probability.item()!=.5:
        raise ValueError('This test marginalizes two equally likely components')
    completion = Completion(mixture.components[0],work/'axes.bin')
    if limit:
        outside = outside[:limit]
        ids = ids[:limit]
    vis = visibility(mixture,rays,ids)
    print(f'Test {len(ids)} valid, {len(outside)} outside, {perf_counter()-start:.1f}s',flush=True)
    probes = probes_for_test()
    chunks,masses = [],[]
    for batch,idx in enumerate(outside.split(NORMAL_BATCH)):
        first,second = [integrate(f,rays[idx],truth[idx],completion,probes,NORMAL_SEED+batch)
                        for f in mixture.components]
        sample,mass = [t.lerp(x,y,.5) for x,y in zip(second,first)]
        if not batch:
            # The original CUDA evaluator is independent of the new quadrature loop.
            old,p,_ = mixture.response(rays[idx],probes,PAIRS,generator(NORMAL_SEED),
                                       paired=True,return_mass=True)
            t.testing.assert_close(sample[0],old,atol=2.e-6,rtol=1.e-5)
            t.testing.assert_close(mass,p,atol=1.e-6,rtol=1.e-5)
        chunk,m = measure(sample,mass,truth[idx],probes)
        chunks.append(chunk)
        masses.append(m)
        if batch%32==0:
            print(f'Batch {batch}, {completion.count:,} intervals, {perf_counter()-start:.1f}s',flush=True)
    values = t.cat(chunks,dim=1).cpu().numpy().astype(np.float64)
    hit = (rays[outside,6:8].sum(1)>0).cpu().numpy()
    supported = hit & (t.cat(masses).cpu().numpy()>=.02)
    nodes = outside.cpu().numpy()//(len(rays)//mixture.count)
    result = dict(valid=len(ids),outside=len(outside),mesh_hits=int(hit.sum()),supported=int(supported.sum()),
                  pairs=PAIRS,probes=len(probes)-1,full_brier=float(vis['full_brier'].mean()),
                  weighted_score=float(vis['weighted_score'].mean()),diagnostics=completion.summary(),
                  stats={},paired={})
    for i,name in enumerate(MODELS):
        stats,paired = {},{}
        for k,mask in enumerate((slice(None),slice(None),hit,supported)):
            data = values[:,:,min(k,2)][:,mask]
            stats[METRICS[k]] = float(data[i].mean())
            paired[METRICS[k]] = paired_delta(data[i],data[0],nodes[mask])
        result['stats'][name],result['paired'][name] = stats,paired
        print(name,stats,flush=True)
    result['contrasts'] = {}
    for old,new in (('keep','moment'),('recenter','moment'),('unit','moment'),
                    ('flat','projected'),('moment','projected'),('projected','best')):
        changes = result['contrasts'][new+'-'+old] = {}
        for k,mask in enumerate((slice(None),slice(None),hit,supported)):
            data = values[:,:,min(k,2)][:,mask]
            changes[METRICS[k]] = paired_delta(data[MODELS.index(new)],data[MODELS.index(old)],nodes[mask])
    archive = ROOT/'mixture-196/test.json'
    if not limit and archive.exists():
        old = json.loads(archive.read_text())['stats']['shared']
        for key in ('full_brier','weighted_score',*METRICS[:3]):
            value = result[key] if key in result else result['stats']['baseline'][key]
            np.testing.assert_allclose(value,old[key],rtol=0.,atol=2.e-7)
    out = work/('pilot.json' if limit else 'test.json')
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(out,perf_counter()-start,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=DEFAULT)
    p.add_argument('--limit',type=int,default=0,help='Pilot on the first N rays, never overwrite the full test')
    args = p.parse_args()
    run(args.work,args.limit)
