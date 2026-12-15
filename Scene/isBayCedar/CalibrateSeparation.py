"""Recalibrate visibility after forced GP separation by a shared additive mean shift.

The tensors, amplitudes and mean difference are immutable throughout. The shift
is a single trilinear scalar field over the original active canopy nodes.
"""
import argparse
from time import perf_counter
from pathlib import Path

import numpy as np
import torch as t

from DirectionalCanopy import quadratic
from FitJointNormal import generator, shuffled
from FitVisibility import DEVICE, load_chords, score
from ForceSeparation import WORK, ROOT, BASE, SHARED, read, write
from MixtureCanopy import MixtureCanopy
from shutil import copyfile


def predict(mix,rays,volume,pairs,rng):
    # Only the common mean needs an adjoint. Keep both large filter banks
    # out of autograd and evaluate each branch using the same coefficients.
    coords = mix.coords(rays)
    shift = mix.interpolate(volume,coords)[0]
    coeff = quadratic(rays[:,3:6]).T[:,:,None]
    xi = t.randn(len(rays)*pairs,len(mix.components[0].lattice),device=rays.device,generator=rng)
    def branch(f):
        with t.no_grad():
            par = mix.interpolate(f.vol,coords)
            m,s = par[:2]
            q = (par[2:]*coeff).sum(0)
            b,z,_ = f.filtered_noise(q,xi,pairs)
        ratio = ((m+shift)/s.clamp_min(1.e-4))[:,None]
        u = t.cat(((ratio+z)/b[:,None],(ratio-z)/b[:,None])).flatten(0,1)
        left,right = u[:,:51].min(1).values,u[:,50:].min(1).values
        y = t.special.ndtr(t.stack((left,right,t.minimum(left,right)),1))
        return y.view(2,len(rays),pairs,3).mean(0)
    a = branch(mix.components[0])
    b = branch(mix.components[1])
    ref = 1.-rays[:,6:8]
    return t.lerp(b,a,mix.probability), t.cat((ref,ref.prod(1,keepdim=True)),dim=1)


def fit(work,epochs,control=False):
    t.set_num_threads(3)
    start = perf_counter()
    folder = SHARED if control else work/'split/fitted'
    out = work/('refit' if control else 'calibrated')
    out.mkdir(parents=True,exist_ok=True)
    mode = read(folder/'mixture.json')['mode']
    mix = MixtureCanopy(BASE,2.,mode)
    mix.write(mix.params(mix.warm_start(folder)))
    first = mix.components[0]
    batch,accumulate = 8192,24
    rays,train,val = load_chords(ROOT/'joint-normal-196/chords32.f32',mix,batch)
    volume = t.zeros_like(first.vol[:,:1],requires_grad=True)
    weights = t.tensor([.25,.25,.50],device=DEVICE)
    update = volume.new_zeros(first.count,requires_grad=True)
    opt = t.optim.Adam([update],lr=.08)
    order,noise = generator(1251),generator(6575)
    log = dict(config=dict(name=out.name,mixture=mode,epochs=epochs,max_ell=2.,
                          visibility_weight=1.,weight=0.,batch=batch,accumulate=accumulate,
                          lr=.08,regularization=.002,shift_cap=.85),train=len(train),holdout=len(val),stats={})

    @t.no_grad()
    def commit():
        volume.view(-1)[first.active] = update

    @t.no_grad()
    def check(label):
        rng = generator(78291)
        sums = t.zeros(3,device=DEVICE,dtype=t.float64)
        for ids in val.split(4096):
            pred,y = predict(mix,rays[ids],volume,8,rng)
            sums += t.stack(((score(pred,y)*weights).sum(1),pred[:,:,2].mean(1),y[:,2])).double().sum(1)
        stats = dict(zip(('weighted_score','transmission','mesh'),(sums/len(val)).tolist()))
        stats.update(shift_rms=float(update.square().mean().sqrt()),elapsed=perf_counter()-start)
        log['stats'][label] = stats
        write(out/'fit.json',log)
        print(label,stats,flush=True)

    # Compare values and mean derivatives with the original training operator.
    probe = rays[val[:64]]
    a,y = predict(mix,probe,volume,4,generator(4))
    b,z = mix.sample(probe,4,generator(4))
    t.testing.assert_close(a,b)
    t.testing.assert_close(y,z)
    g, = t.autograd.grad(a.sum(),volume)
    ga,gb = t.autograd.grad(b.sum(),[f.vol for f in mix.components])
    t.testing.assert_close(g,ga[:,:1]+gb[:,:1],atol=1.e-5,rtol=2.e-5)
    del a,b,g,ga,gb
    check('shared' if control else 'split')
    for epoch in range(epochs):
        opt.param_groups[0]['lr'] = .08*.65**epoch
        for chunk in shuffled(train,order).split(batch*accumulate):
            commit()
            adj = t.zeros_like(update)
            for ids in chunk.split(batch):
                pred,y = predict(mix,rays[ids],volume,4,noise)
                loss = (score(pred,y)*weights).sum()/len(chunk)
                grad, = t.autograd.grad(loss,volume)
                adj += grad.flatten()[first.active]
            opt.zero_grad(set_to_none=True)
            (t.dot(adj,update)+.002*update.square().mean()).backward()
            opt.step()
            with t.no_grad():
                update.clamp_(-.85,.85)
        commit()
        check('epoch-'+str(epoch+1))

    dest = out/'fitted'
    dest.mkdir(parents=True,exist_ok=True)
    for name in ('precision.f32','precision2.f32','sigma.f32','mixture.json'):
        copyfile(folder/name,dest/name)
    shift = update.detach().cpu().numpy()*first.s0
    for name in (('mean.f32',) if control else ('mean.f32','mean2.f32')):
        mean = np.fromfile(folder/name,dtype='<f4')
        mean[first.index] += shift
        if not np.isfinite(mean).all():
            raise FloatingPointError(name)
        mean.tofile(dest/name)
    print('Exported',out,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--control',action='store_true',help='Fit the same shared mean shift to the unmodified baseline')
    args = p.parse_args()
    if args.epochs<1:
        p.error('At least one epoch required')
    fit(args.work,args.epochs,args.control)
