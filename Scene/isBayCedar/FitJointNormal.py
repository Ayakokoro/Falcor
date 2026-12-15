"""Fine-tune Bay Cedar visibility with a first-hit Lambert response loss (CUDA).

The training surrogate uses the same 1D Gaussian projection as FitVisibility.
The default experiment keeps the renderer, material, isotropic kernel and
transverse gradient distribution fixed. --directional also learns precision.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch as t
import torch.nn.functional as F

from FitVisibility import Canopy, DEFAULT, DEVICE, load_chords, score, evaluate


def directions(n, phase):
    """Equal-area spherical Fibonacci probes, distinct for training and testing."""
    i = t.arange(n, device=DEVICE)
    a = i * (math.pi * (3 - math.sqrt(5))) + phase
    y = 1 - 2*(i+.5)/n
    r = (1-y*y).sqrt()
    return t.stack((r*a.cos(), y, r*a.sin()), dim=1)


def hermite(y0, y1, m0, m1):
    d = y1-y0
    return y0, m0, 3*d-2*m0-m1, m0+m1-2*d


def jet(poly, u):
    a,b,c,d = poly
    return a+u*(b+u*(c+u*d)), b+u*(2*c+u*(3*d))


def crossing(poly):
    # Endpoints bracket a downward crossing. If the cubic turns twice, the
    # first minimum may already be negative. Bracket that earlier root first.
    with t.no_grad():
        _,b,c,d = poly
        disc = c*c-3*d*b
        sq = disc.clamp_min(0).sqrt()
        minimum = t.where(c>0, -b/(c+sq), (sq-c)/(3*d))
        early = (disc>0) & (minimum>0) & (minimum<1) & (jet(poly, minimum)[0] <= 0)
        lo,hi = t.zeros_like(b), t.where(early, minimum, 1.)
        for _ in range(12):
            mid = .5*(lo+hi)
            positive = jet(poly, mid)[0] > 0
            lo = t.where(positive, mid, lo)
            hi = t.where(positive, hi, mid)
        u = .5*(lo+hi)
    # Implicit derivative of a simple zero. Cap sensitivity at grazing hits.
    value, slope = jet(poly, u)
    return (u-value/slope.detach().clamp_max(-1.e-4)).clamp(0.,1.)


class JointCanopy(Canopy):
    def __init__(self, base):
        super().__init__(base)
        # Analytic derivative of the normalized Gaussian lattice weights used
        # by the original visibility fitter, including its smooth cutoff.
        lattice = t.arange(-31,32,device=DEVICE)*self.spacing
        x = (self.t[:,None]-lattice[None,:])/self.ell
        v = ((3.-x.abs())*2.).clamp(0,1)
        w = (-x.square()).exp()*v.square()*(3-2*v)
        dw = (-2*x*w-12*x.sign()*v*(1-v)*(-x.square()).exp())/self.ell
        norm = w.norm(dim=1,keepdim=True)
        w = w / norm
        dw = (dw - (dw*w).sum(1,keepdim=True)*w) / norm
        self.db = dw.sum(1)/math.sqrt(len(lattice))
        self.dP = (dw-dw.mean(1,keepdim=True)).T.contiguous()
        self.dt = 8./(len(self.t)-1)
        self.stride = t.tensor([1,self.shape[2],self.shape[1]*self.shape[2]], device=DEVICE)
        self.limit = t.tensor(self.shape[::-1],device=DEVICE)-1
        self.offset = t.tensor([[i&1,(i>>1)&1,i>>2] for i in range(8)], device=DEVICE)
        self.steps = (self.stride*self.offset).sum(1)

    def warm_start(self, folder):
        def active(name):
            raw = np.memmap(folder/(name+'.f32'), mode='r', dtype='<f4', shape=self.shape)
            return t.as_tensor(raw.ravel()[self.index], device=DEVICE)/self.s0
        return t.stack((active('mean')-self.u0, active('sigma').log()))

    def spatial(self, xyz):
        # Explicit trilinear derivatives so that gradients flow to the VDB
        # corners and to the moving hit. Grid axes are xyz, storage is zyx.
        pos = xyz.clamp(min=0).minimum(self.limit)
        cell = pos.long().minimum(self.limit-1)
        a = pos-cell
        idx = (cell*self.stride).sum(1,keepdim=True) + self.steps
        corners = self.vol.view(self.vol.shape[1],-1)[:,idx]
        x,y,z = t.where(self.offset.bool(), a[:,None], 1-a[:,None]).unbind(2)
        dx,dy,dz = (2*self.offset-1).float().unbind(1)
        weights = t.stack((x*y*z, dx*y*z, x*dy*z, x*y*dz), dim=-1)
        # [N,channels,4] with value and three derivatives per component.
        return t.bmm(corners.transpose(0,1), weights)

    def normals(self, r, j, z0, z1, dz0, dz1, transverse):
        # One cubic on the discrete bracket. The shader additionally splits at
        # voxel boundaries and uses lattice knots rather than these half steps.
        axis = r[:,3:6]
        origin = r[:,:3]+self.t[j,None]*axis
        l,h = self.spatial(t.cat((origin,origin+self.dt*axis))).chunk(2)

        def endpoint(v, z, dz):
            m,s = v.unbind(1)
            slope = ((m[:,1:]+z[:,None]*s[:,1:])*axis).sum(1)+s[:,0]*dz
            return m[:,0]+s[:,0]*z, self.dt*slope

        # Evaluate the same two trilinear endpoints in grid coordinates.
        f0,m0 = endpoint(l,z0,dz0)
        f1,m1 = endpoint(h,z1,dz1)
        poly = hermite(f0,f1,m0,m1)
        u = crossing(poly)
        axial = jet(poly,u)[1]/self.dt
        z = jet(hermite(z0,z1,self.dt*dz0,self.dt*dz1),u)[0]
        m,s = self.spatial(origin+(self.dt*u[:,None])*axis).unbind(1)
        g = m[:,1:]+z[:,None]*s[:,1:]
        # Project a 3D standard normal onto the transverse plane. Its two
        # surviving components have the same law as latticeRawSurfaceGradient.
        g = g + (s[:,:1]/self.ell)*transverse
        g = g + (axial-(g*axis).sum(1))[:,None]*axis
        return self.orient(g,axis)

    @staticmethod
    def orient(g,axis):
        g = t.where((g*axis).sum(1,keepdim=True)>0, -g, g)
        return F.normalize(t.where(g.square().sum(1,keepdim=True)>1.e-12, g, -axis),dim=1)

    def thresholds(self, rays, pairs, rng):
        m,s = self.interpolate(self.vol, self.coords(rays))
        xi = t.randn(len(rays)*pairs,len(self.P), device=DEVICE, generator=rng)
        z,dz = xi @ self.P, xi @ self.dP
        z = t.cat((z,-z))
        dz = t.cat((dz,-dz))
        owner = t.arange(len(rays),device=DEVICE).repeat_interleave(pairs).repeat(2)
        x = ((m/s.clamp_min(1.e-4))[owner]+z)/self.b
        def reconstruct(k,j,Z,noise3):
            def noise(i):
                return z[k,i]+self.b[i]*Z, dz[k,i]+self.db[i]*Z
            z0,dz0 = noise(j)
            z1,dz1 = noise(j+1)
            return self.normals(rays[owner[k]],j,z0,z1,dz0,dz1,noise3)
        return x,reconstruct

    def response(self, rays, probes, pairs, rng, paired=False, return_mass=False):
        """Conditional quadrature over *all* non-negligible first-hit intervals."""
        x,reconstruct = self.thresholds(rays,pairs,rng)
        survival = t.special.ndtr(x.cummin(1).values)
        prob = survival[:,:-1] - survival[:,1:]
        k,j = t.where(prob > 1.e-6)
        mass = prob[k,j]
        # Given the residual vector, U=Phi(-Z) is uniform. Draw it inside the
        # current record interval. Keep both its bounds and its mass in autograd.
        if paired:
            # Key the draws by (ray, residual, interval) across different
            # fields, even if the number of record minima changes.
            eta = t.rand(prob.shape,device=DEVICE,generator=rng)[k,j]
            noise3 = t.randn(*prob.shape,3,device=DEVICE,generator=rng)[k,j]
        else:
            eta = t.rand(mass.shape,device=DEVICE,generator=rng)
            noise3 = t.randn(len(j),3,device=DEVICE,generator=rng)
        U = survival[k,j+1]+mass*eta
        Z = -t.special.ndtri(U.clamp(6.e-8,1-6.e-8))
        n = reconstruct(k,j,Z,noise3)
        vals = (n @ probes.T).relu()*mass[:,None]
        result = vals.new_zeros(len(x),len(probes)).index_add_(0,k,vals)
        samples = result.view(2,len(rays),pairs,-1).mean(0)
        if return_mass:
            # Use exactly the mass retained by the numerator, including its
            # derivative. Initial-inside events have no entrance normal.
            pm = mass.new_zeros(len(x)).index_add_(0,k,mass)
            return samples, pm.view(2,len(rays),pairs).mean(0), survival[:,0].mean()
        return samples, survival[:,0].mean(), (1.-survival[:,-1]).mean()


def conditional_loss(s, mass, target):
    """Two independent estimates of E[cos+ | entrance] on mesh-hit rays.

    Self-normalization has finite-sample bias. Products of disjoint halves
    avoid directly penalizing the variance of individual normal samples.
    """
    def half(c,p):
        p = p.mean(1,keepdim=True)
        return c.mean(1)/p.clamp_min(.02)-target, p[:,0]>=.02
    (a,ok_a),(b,ok_b) = [half(c,p) for c,p in zip(s.chunk(2,1),mass.chunk(2,1))]
    ok = ok_a & ok_b
    return ((a*b).mean(1)*ok).sum()/ok.sum().clamp_min(1), ok.sum()


def normal_data(field, path, rays, ids, batch):
    raw = np.memmap(path,mode='r',dtype='<f4').reshape(len(rays),4)
    gt = t.from_numpy(raw.copy()).to(DEVICE)
    n = gt[:,:3]
    hit = rays[:,6:8].sum(1)>0
    if (not t.isfinite(gt).all() or not t.allclose(n.norm(dim=1),hit.float(),atol=.0002)
            or (n*rays[:,3:6]).sum(1).max()>.0002 or gt[:,3].abs().max()>4.0001
            or ((gt[:,3] < 0) & (rays[:,6]==0)).any()
            or ((gt[:,3] > 0) & (rays[:,6]!=0)).any()):
        raise ValueError('Invalid or misaligned first-hit sidecar')
    return n, outside_ids(field,rays,ids,batch)


@t.no_grad()
def outside_ids(field,rays,ids,batch):
    # A random start inside has no entrance normal. Freeze an outside-start
    # subset using the visibility-only field, identical for all variants.
    def outside(i):
        r = rays[i]
        p = r[:,:3]-4*r[:,3:6]
        m,s = field.interpolate(field.vol[:,:2], (p*field.norm-1.)[None,None,:,None])
        return m[:,0] > 5*s[:,0]
    return ids[t.cat([outside(i) for i in ids.split(batch)])]


@t.no_grad()
def measure(field, rays, n, test, probes, batch, pairs, seed):
    rng = t.Generator(device=DEVICE).manual_seed(seed)
    sums = t.zeros(8, device=DEVICE, dtype=t.float64)
    for ids in test.split(batch):
        s, start, hit = field.response(rays[ids],probes,pairs,rng)
        truth = (n[ids] @ probes.T).relu()
        err = score(s,truth)
        sums += t.stack((err[:,:-1].mean(), err[:,-1].mean(), s[:,:,:-1].mean(),
                         truth[:,:-1].mean(), s[:,:,-1].mean(), truth[:,-1].mean(),
                         1-start, hit)).double()*len(ids)
    values = (sums/len(test)).cpu().tolist()
    keys = ('lambert_mse','sun_mse','lambert','mesh_lambert','sun','mesh_sun','start_inside','hit')
    if not np.isfinite(values).all():
        raise FloatingPointError('Invalid normal loss')
    print(f'  first-hit MSE={values[0]:.8f} sun={values[1]:.8f} inside={values[6]:.3g}', flush=True)
    return dict(zip(keys, values))


def probes_for_test():
    sun = F.normalize(t.tensor([[-.69,.68,.25]],device=DEVICE),dim=1)
    return t.cat((directions(32,1.872),sun))


def shuffled(ids, rng):
    return ids[t.randperm(len(ids),device=DEVICE,generator=rng)]


def generator(seed):
    return t.Generator(device=DEVICE).manual_seed(seed)


def fit(args):
    t.set_num_threads(4)
    start = perf_counter()
    if args.mixture:
        from MixtureCanopy import MixtureCanopy
        field = MixtureCanopy(args.base/'base', args.max_ell, args.mixture)
    elif args.directional:
        from DirectionalCanopy import DirectionalCanopy
        field = DirectionalCanopy(args.base/'base',args.max_ell,args.kernel_pair)
    else:
        field = JointCanopy(args.base/'base')
    initial = field.warm_start(args.base/'full/fitted')
    field.write(field.params(initial))
    data = args.data or args.work
    rays, train, val = load_chords(data/'chords32.f32',field,args.batch)
    n, train_n = normal_data(field,data/'normals32.f32',rays,train,args.batch)
    val_n = outside_ids(field,rays,val,args.batch)
    val_n = shuffled(val_n,generator(812))[:args.validation]
    print(f'Normal supervision {len(train_n)} training, {len(val_n)} validation',flush=True)
    log = dict(normal_train=len(train_n),train=len(train),validation=len(val),normal_validation=len(val_n),
               config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, stats={})
    weights = t.tensor([.25,.25,.50],device=DEVICE)
    probes = directions(12,0.)
    out = args.work/args.name
    if not args.directional and (out/'fitted/precision.f32').exists():
        raise ValueError('Use a different name for an isotropic fit')
    if not (args.kernel_pair or args.mixture) and (out/'fitted/precision2.f32').exists():
        raise ValueError('Use a different name for a single-kernel fit')
    if (out/'fitted').exists() and (args.mixture or (out/'fitted/mixture.json').exists()):
        old = out/'fitted/mixture.json'
        if not old.is_file() or json.loads(old.read_text())['mode']!=args.mixture:
            raise ValueError('Use separate names for different mixture modes')
    out.mkdir(parents=True,exist_ok=True)

    def report(label,update):
        large = args.max_ell>.55
        rec = evaluate(field,rays,val,min(args.batch,4096) if large else args.batch,update,label)
        rec.update(measure(field,rays,n,val_n,probes_for_test(),
                           min(args.normal_batch,2048) if large else args.normal_batch,4,2571))
        if args.mixture:
            rec['probability_first'] = float(field.probability.detach())
            print('  P(first)',rec['probability_first'],flush=True)
        rec['seconds'] = perf_counter()-start
        log['stats'][label]=rec
        (out/'fit.json').write_text(json.dumps(log,indent=2,allow_nan=False))
        print(f'{rec["seconds"]:.2f}s elapsed',flush=True)

    report('original',initial)
    residual = field.initialize(args.init or args.work/'init/initial.npy') if args.mixture else t.zeros_like(initial)
    residual.requires_grad_()
    variables = [residual]
    if args.mixture=='full':
        variables.append(field.logit)
    optimizer = t.optim.Adam(variables,lr=args.lr)
    order_rng, order_n_rng = generator(1251),generator(1252)
    rng,rng_n = generator(6575),generator(6576)
    for epoch in range(args.epochs):
        used = t.zeros((),device=DEVICE,dtype=t.int64)
        eligible = 0
        order = shuffled(train,order_rng)
        if args.steps:
            order = order[:args.steps*args.batch]
        normal_ids = shuffled(train_n,order_n_rng)
        cursor = 0
        optimizer.param_groups[0]['lr'] = args.lr*(.75**epoch)
        for chunk in order.split(args.batch*args.accumulate):
            optimizer.zero_grad(set_to_none=True)
            params = field.params(initial+residual)
            field.write(params)
            adjoint = t.zeros_like(params)
            for ids in chunk.split(args.batch):
                loss = 0.
                if args.visibility_weight:
                    sample,y = field.sample(rays[ids],4,rng)
                    loss = args.visibility_weight*(score(sample,y)*weights).sum()/len(ids)
                if args.weight:
                    ni = normal_ids[cursor:cursor+args.normal_batch]
                    cursor += args.normal_batch
                    if len(ni)<args.normal_batch:
                        raise ValueError('Not enough outside-start rays for this batch ratio')
                    if args.conditional:
                        # Use only mesh hits. Chords with no observed normal
                        # must not act as black Lambertian observations here.
                        ni = ni[rays[ni,6:8].sum(1)>0]
                    target = (n[ni] @ probes.T).relu()
                    if args.conditional:
                        s,p,_ = field.response(rays[ni],probes,args.pairs,rng_n,return_mass=True)
                        angular, retained = conditional_loss(s,p,target)
                        used += retained
                        eligible += len(ni)
                    else:
                        s,_,_ = field.response(rays[ni],probes,args.pairs,rng_n)
                        angular = score(s,target).mean()
                    loss = loss+args.weight*angular
                if args.mixture:
                    field.accumulate(loss,adjoint,len(ids)/len(chunk))
                else:
                    grad, = t.autograd.grad(loss,field.vol)
                    adjoint.add_(grad.view(len(initial),-1)[:,field.active],alpha=len(ids)/len(chunk))
            prior = field.prior(residual) if args.mixture else (
                      .012*residual[0].square().mean()+.024*residual[1].square().mean()
                     +.002*residual[2:].square().sum()/(field.count*(2 if args.kernel_pair else 1)))
            ((adjoint*params).sum()+args.regularization*prior).backward()
            optimizer.step()
            with t.no_grad():
                if not args.mixture:
                    residual[0].clamp_(-.65,.65)
                    residual[1].clamp_(-.33,.33)
                if args.directional:
                    field.project(residual)
        fitted = initial+residual.detach()
        if args.conditional:
            log.setdefault('conditional_train',[]).append(dict(eligible=eligible,used=int(used)))
            print(f'Conditional loss used {int(used)}/{eligible} mesh hits',flush=True)
        report('epoch-'+str(epoch+1),fitted)
    # Fixed budget comparison. No selection on held-out light or camera.
    field.export(out/'fitted',fitted)
    print(f'Exported {out} in {perf_counter()-start:.1f}s',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=DEFAULT.parent/'visibility-fit-196')
    parser.add_argument('--work',type=Path,default=DEFAULT.parent/'joint-normal-196')
    parser.add_argument('--data',type=Path,help='Directory with the training ray and normal sidecar files')
    parser.add_argument('--visibility-weight',type=float,default=1.,help='Set to 0 to omit the explicit T objective')
    parser.add_argument('--max-ell',type=float,default=.55,help='Maximum principal correlation length in voxels')
    parser.add_argument('--conditional',action='store_true',help='Supervise conditional angular response at mesh hits')
    parser.add_argument('--regularization',type=float,default=1.,help='Prior strength relative to the standard joint fit')
    parser.add_argument('--name')
    parser.add_argument('--weight',type=float,default=8.)
    parser.add_argument('--directional',action='store_true',help='Fit bounded per-node 3x3 precision as well')
    parser.add_argument('--kernel-pair',action='store_true',help='Sum two independent directional fields with equal variance')
    parser.add_argument('--mixture',choices=['shared','means','full'],help='Marginalize two directional GP components per chord')
    parser.add_argument('--init',type=Path,help='Initial normalized precision matrices generated by InitMixture.py')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--lr',type=float,default=.04)
    parser.add_argument('--accumulate',type=int,default=24)
    parser.add_argument('--steps',type=int,default=0,help='Limit batches per epoch for a smoke test')
    parser.add_argument('--batch',type=int,default=32768)
    parser.add_argument('--normal-batch',type=int,default=4096)
    parser.add_argument('--pairs',type=int,default=2)
    parser.add_argument('--validation',type=int,default=32768)
    args = parser.parse_args()
    if (args.mixture and args.kernel_pair) or (args.init and not args.mixture):
        parser.error('Use --mixture with a directional initialization and without --kernel-pair')
    args.directional = args.directional or args.kernel_pair or bool(args.mixture)
    args.name = args.name or args.mixture or ('pair' if args.kernel_pair else 'tensor' if args.directional else 'joint')
    if (min(args.batch,args.normal_batch,args.validation,args.epochs,args.accumulate)<1
            or args.pairs<2 or args.steps<0 or args.weight<0 or args.lr<=0
            or args.visibility_weight<0 or args.visibility_weight+args.weight<=0
            or args.regularization<0 or (args.conditional and (args.pairs%2 or args.weight<=0))
            or (not args.directional and args.max_ell!=.55)):
        parser.error('Invalid fitting arguments')
    fit(args)
