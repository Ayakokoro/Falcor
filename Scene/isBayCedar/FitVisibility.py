"""Fit isBayCedar canopy GPIS visibility from double-sided triangle chords, without camera images.

Needs CUDA PyTorch. See the isBayCedar README for the two input generation commands.
The mean update is in units of the original sigma. The amplitude update is logarithmic.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch as t
import torch.nn.functional as F


DEFAULT = Path(__file__).resolve().parents[2] / 'build/isBayCedar/visibility-fit'
DEVICE = 'cuda'


class Canopy:
    def __init__(self, base):
        info = json.loads((base/'field.json').read_text())
        self.shape = tuple(info['shape'])
        h = info['voxel_size']
        self.s0 = .24*h
        self.base = base
        self.ell = info['min_ell']/h
        self.spacing = info['spacing']/h
        if not np.allclose([self.ell, self.spacing], [.32, .16]):
            raise ValueError('Expected the standard foliage bake with spacing = 0.5 ell')
        def grid(k):
            return np.memmap(base/(k+'.f32'), dtype='<f4', mode='r').reshape(self.shape)
        mu, sd, ell = map(grid, ('mean','sigma','ell'))
        mask = sd > .1*h
        self.index = np.flatnonzero(mask)
        self.count = len(self.index)
        if not self.count or not np.allclose(sd[mask], self.s0) or not np.allclose(ell[mask], .32*h):
            raise ValueError('Invalid canopy or a nonconstant canopy kernel')
        self.active = t.as_tensor(self.index, device=DEVICE)
        self.vol = t.empty((1, 2, *self.shape), device=DEVICE)
        for i, values in enumerate([mu, sd]):
            self.vol[0,i].copy_(t.from_numpy(np.array(values)))
        self.vol /= self.s0
        self.u0 = self.vol[0,0].flatten()[self.active]
        self.wood = ((self.vol[:,1:]>0) & (self.vol[:,1:]<.5)).float()
        # Share updates among nodes with similar local and neighborhood mean before
        # fitting per-node residuals. This prevents the rarest twigs from overfitting.
        around = F.avg_pool3d(self.vol[:,0:1], 3, stride=1, padding=1).flatten()[self.active]
        self.group = ((self.u0*4).floor().long().clamp(-8,15)+8)*16 + (around*4).long().clamp(0,15)
        self.vol.requires_grad_(True)
        self.norm = 2./(t.tensor(self.shape[::-1], device=DEVICE, dtype=t.float32)-1)
        self.t = t.linspace(-4., 4., 101, device=DEVICE)
        # A common normal variate along the constant lattice direction is integrated out.
        # The remaining finite GP covariance is P P^T with P = W(I - ee^T).
        lattice = t.arange(-31,32,device=DEVICE)*self.spacing
        r = ((self.t[:,None]-lattice[None,:])/self.ell).abs()
        blend = ((3.-r)*2.).clamp(0,1)
        W = t.exp(-r.square()) * blend.square()*(3.-2.*blend)
        W = W / W.norm(dim=1,keepdim=True)
        self.b = W.sum(1)/math.sqrt(len(lattice))
        self.P = (W-W.mean(1,keepdim=True)).T.contiguous()
        if not t.allclose(self.P.square().sum(0)+self.b.square(), t.ones_like(self.t), atol=1e-5):
            raise ValueError('Expected unit point variance')

    def coords(self, rays):
        pos = rays[:,None,:3] + self.t[None,:,None]*rays[:,None,3:6]
        return (pos*self.norm-1.)[None,None]

    @staticmethod
    def interpolate(grid, coords):
        return F.grid_sample(grid, coords, align_corners=True, padding_mode='border')[0,:,0]

    @t.no_grad()
    def write(self, param):
        self.vol.view(2,-1)[:,self.active] = param

    def params(self, update):
        return t.stack((self.u0+update[0], update[1].exp()))

    def sample(self, rays, pairs, rng):
        m, s = self.interpolate(self.vol, self.coords(rays))
        u = m/s.clamp_min(1.e-4)
        # Positive means outside. The same noise is used on both halves and the full chord.
        xi = t.randn(len(rays), pairs, len(self.P), device=DEVICE, generator=rng)
        noise = xi @ self.P
        x = (u[:,None] + t.cat((noise,-noise),dim=1)) / self.b
        a = x[:,:,:51].min(2).values
        b = x[:,:,50:].min(2).values
        cum = t.special.ndtr(t.stack((a,b,t.minimum(a,b)), dim=-1))
        target = 1.-rays[:,6:8]
        target = t.cat((target, target.prod(1,keepdim=True)),dim=1)
        return (cum[:,:pairs]+cum[:,pairs:])*.5, target

    def export(self, folder, update):
        folder.mkdir(parents=True, exist_ok=True)
        params = (self.params(update)*self.s0).detach().cpu().numpy()
        for name, val in zip(('mean.f32','sigma.f32'),params):
            data = np.fromfile(self.base/name, dtype='<f4')
            data[self.index] = val
            if not np.isfinite(data).all():
                raise FloatingPointError(name)
            data.tofile(folder/name)


def score(samples, y):
    # Use products of independent antithetic pairs to avoid fitting Monte Carlo variance.
    d = samples - y[:,None]
    n = d.shape[1]
    return (d.sum(1).square()-d.square().sum(1))/(n*(n-1))


def load_chords(path, field, batch):
    raw = np.memmap(path, dtype='<f4', mode='r').reshape(field.count, -1, 8)
    if raw.shape[1]<2:
        raise ValueError('Need at least one held-out chord and one training chord per node')
    rays = t.from_numpy(raw.copy()).to(DEVICE).flatten(0,1)
    if not t.isfinite(rays).all() or not t.allclose(rays[:,3:6].norm(dim=1), t.ones(len(rays),device=DEVICE), atol=1.e-4):
        raise ValueError('Invalid chord geometry')
    # Any sample touching resolved wood invalidates the constant-ell assumption. Leave those
    # nodes and their solids intact, and test the complete tree in the Falcor renders.
    valid = t.cat([(field.interpolate(field.wood, field.coords(r))[0].amax(1)==0)
                   for r in rays.split(batch)])
    ids = t.arange(len(rays), device=DEVICE)
    hold = (ids % raw.shape[1]) == 0
    train = ids[valid & ~hold]
    test = ids[valid & hold]
    print(f'{len(rays)} chords, train={len(train)}, holdout={len(test)}, skipped={int((~valid).sum())}', flush=True)
    return rays, train, test


@t.no_grad()
def evaluate(field, rays, test, batch, update, label):
    field.write(field.params(update))
    rng = t.Generator(device=DEVICE).manual_seed(78291)
    sums = t.zeros(3,3, device=DEVICE, dtype=t.float64)
    for ids in test.split(batch):
        s, y = field.sample(rays[ids], 8, rng)
        sums += t.stack((score(s,y),s.mean(1),y)).sum(1, dtype=t.float64)
    a, pred, mesh = (sums/len(test)).cpu().tolist()
    if not np.isfinite(a).all():
        raise FloatingPointError('Invalid validation loss')
    q = t.quantile(update, t.tensor([.05,.5,.95],device=DEVICE),dim=1).cpu().numpy()
    loss = (a[0]+a[1]+2*a[2])/4
    print(f'{label}: Brier={loss:.7f} full={a[2]:.7f} T={pred[2]:.5f} mesh={mesh[2]:.5f} '
          f'dMu={q[:,0].round(3)} sigmaScale={np.exp(q[:,1]).round(3)}',flush=True)
    return dict(weighted_score=loss, brier=a, prediction=pred, target=mesh,
                mean_shift_in_sigma=q[:,0].tolist(), amplitude_scale=np.exp(q[:,1]).tolist())


def train(args):
    t.manual_seed(77831)
    t.set_num_threads(4)
    start = perf_counter()
    field = Canopy(args.work/'base')
    rays, train_ids, test = load_chords(args.work/args.chords, field, args.batch)
    test = test[t.randperm(len(test),device=DEVICE)[:args.validation]]
    results = dict(nodes=field.count, train=len(train_ids), validation=len(test), ell_in_h=field.ell,
                   spacing_in_h=field.spacing, order=['first_half','second_half','full'], stats={})
    results.update(chords=len(rays), chords_per_node=len(rays)//field.count,
                   pairs=args.pairs, epochs=args.epochs, batch=args.batch, max_shared_steps=args.steps)
    weights = t.tensor([.25,.25,.5],device=DEVICE)
    rng = t.Generator(device=DEVICE).manual_seed(74152)

    def measure(update, label):
        r = evaluate(field,rays,test,args.batch,update,label)
        results['stats'][label]=r
        print(f'{perf_counter()-start:.2f}s elapsed',flush=True)
        return r['weighted_score']

    def gradient(params, indices):
        # Scatter through trilinear interpolation into the dense grid, then retain only
        # the canopy derivatives. The wood, vacuum and length parameters are frozen.
        field.write(params)
        samples, y = field.sample(rays[indices], args.pairs, rng)
        loss = (score(samples,y)*weights).sum()/len(indices)
        g, = t.autograd.grad(loss,field.vol)
        return g.view(2,-1)[:,field.active]

    best = t.zeros(2,field.count,device=DEVICE)
    value = measure(best,'prior')
    table = t.zeros(2,24*16,device=DEVICE,requires_grad=True)
    optimizer = t.optim.Adam([table],lr=.036)
    train_order = train_ids[t.randperm(len(train_ids),device=DEVICE)]
    for it, ids in enumerate(train_order[:args.steps*args.batch].split(args.batch)):
        optimizer.zero_grad(set_to_none=True)
        update = table[:,field.group]
        params = field.params(update)
        g = gradient(params, ids)
        ((g*params).sum()+.004*update[0].square().mean()+.009*update[1].square().mean()).backward()
        optimizer.step()
        with t.no_grad():
            table[0].clamp_(-1.3,1.3)
            table[1].clamp_(-.55,.55)
        if (it+1)%64==0:
            print(f'shared {it+1}, {perf_counter()-start:.1f}s elapsed',flush=True)
    shared = table.detach()[:,field.group]
    field.export(args.output/'shared',shared)
    v = measure(shared,'shared')
    if v<value:
        value,best = v,shared.clone()
    # Optimize a bounded residual at each of the canopy nodes. Chunk the adjoint to
    # keep the volume memory independent of the number of labelled mesh rays.
    residual = t.zeros_like(shared, requires_grad=True)
    optimizer = t.optim.Adam([residual],lr=.065)
    best_label = 'shared' if value==v else 'prior'
    for epoch in range(args.epochs):
        order = train_ids[t.randperm(len(train_ids),device=DEVICE)]
        optimizer.param_groups[0]['lr'] = .065 * (.65**epoch)
        for chunk in order.split(args.batch*24):
            optimizer.zero_grad(set_to_none=True)
            params = field.params(shared+residual)
            g = t.zeros_like(params)
            for ids in chunk.split(args.batch):
                g.add_(gradient(params,ids),alpha=len(ids)/len(chunk))
            ((g*params).sum()+.012*residual[0].square().mean()+.024*residual[1].square().mean()).backward()
            optimizer.step()
            with t.no_grad():
                residual[0].clamp_(-.85,.85)
                residual[1].clamp_(-.38,.38)
        current = shared+residual.detach()
        label = f'node-{epoch+1}'
        v = measure(current,label)
        if v<value:
            value,best,best_label = v,current.clone(),label
    field.export(args.output/'fitted',best)
    results['selected']=best_label
    results['seconds']=perf_counter()-start
    (args.output/'fit.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(f'Selected {best_label} after {results["seconds"]:.2f}s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path,help='Defaults to --work')
    p.add_argument('--chords',default='chords.f32')
    p.add_argument('--batch',type=int,default=32768)
    p.add_argument('--steps',type=int,default=192)
    p.add_argument('--pairs',type=int,default=4)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--validation',type=int,default=262144)
    args=p.parse_args()
    args.output=args.output or args.work
    if args.pairs<2 or min(args.batch,args.steps,args.validation)<=0 or args.epochs<0:
        p.error('Need at least two pairs, positive batch, steps and validation, and nonnegative epochs')
    train(args)
