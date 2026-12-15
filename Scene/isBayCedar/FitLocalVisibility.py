"""Two local visibility controls for the 196^3 Bay Cedar experiment.

A is a trilinear scalar extinction. B is the directional extension of
Macrofacet.slang, with constant sigma, z=mu/sigma and a learned precision.
Everything here, including distances and gradient coordinates, uses voxel
units. The file format is headerless little-endian float32 in ZYX (X fastest)
with a trailing packed xx yy zz xy xz yz dimension on Bq.f32.

Both controls integrate local optical depth from the start of each chord.
They assume unit throughput there, with no additional start-inside term.
The fields cover only the active foliage. Air and resolved wood receive the
same zero-hazard sentinel and wood is excluded using the GP fitter's mask.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch as t

from FitVisibility import Canopy, load_chords, DEFAULT

ROOT = DEFAULT.parent
OUT = ROOT/'four-way-196/local'
EYE = [1.,1.,1.,0.,0.,0.]
UNPACK = [[0,3,4],[3,1,5],[4,5,2]]
PACK = ([0,1,2,0,0,1],[0,1,2,1,2,2])
ELL = .32
WEIGHTS = [.25,.25,.5]
FILES = [('A',slice(0,1)),('B',slice(1,2)),('Bq',slice(2,8))]


def pdf(x):
    return (-.5*x.square()).exp() * (1./math.sqrt(2*math.pi))


def cdf(x):
    return .5*t.erfc(-math.sqrt(.5)*x)


def rate(u, g, q):
    # g = -D_d u, q = d^T Q d. For unit variance, the expected positive
    # projected Gaussian derivative is g Phi(g/s) + s phi(g/s).
    s = q.clamp_min(1.e-8).sqrt()
    v = g/s
    tau = (pdf(u)/cdf(u).clamp_min(1.e-20))*(g*cdf(v)+s*pdf(v))
    return t.where(u < 5.99, tau.clamp_min(0.), 0.)


class LocalModel:
    def __init__(self, shape, values, active=None):
        self.shape = tuple(shape)
        self.values = values
        dev = values.device
        self.xyz = t.tensor(self.shape[::-1],device=dev)
        self.stride = t.tensor([1,self.shape[2],self.shape[1]*self.shape[2]],device=dev)
        self.off = t.tensor([[i&1,i>>1&1,i>>2] for i in range(8)],device=dev)
        self.delta = (self.off*self.stride).sum(1)
        self.signs = 2*self.off.float()-1.
        self.index = None
        if active is not None:
            # Spread writes from the fixed background over many duplicate rows
            # so that atomic adds in the gather adjoint do not serialize.
            self.index = t.arange(math.prod(shape),device=dev)%65536+len(active)
            self.index[active] = t.arange(len(active),device=dev)

    @classmethod
    def load(cls, folder=OUT, shape=(196,196,196), device='cuda'):
        values = np.empty((math.prod(shape),8),dtype=np.float32)
        for name, sl in FILES:
            raw = np.fromfile(Path(folder)/(name+'.f32'),dtype='<f4')
            values[:,sl] = raw.reshape(len(values),sl.stop-sl.start)
        return cls(shape,t.from_numpy(values).to(device))

    @t.no_grad()
    def export(self, folder):
        data = self.values if self.index is None else self.values[self.index]
        if not t.isfinite(data).all():
            raise FloatingPointError('Non-finite fitted field')
        values = data.cpu().numpy()
        for name, sl in FILES:
            values[:,sl].astype('<f4').tofile(folder/(name+'.f32'))

    def optical_depth(self, rays, width=.25):
        """[N, 8/width, 2] optical depth increments on [-4,4], order A B."""
        if not math.isfinite(width) or width<=0:
            raise ValueError('Midpoint step must be finite and positive')
        count = round(8./width)
        if count < 2 or not math.isclose(count*width,8.):
            raise ValueError('width must divide 8')
        mid = (t.arange(count,device=rays.device)+.5)*width-4.
        d = rays[:,3:6]
        p = (rays[:,None,:3]+d[:,None]*mid[None,:,None]).reshape(-1,3)
        p = p.clamp_min(0.).minimum(self.xyz-1)
        cell = p.long().minimum(self.xyz-2)
        x,y,z = p.sub(cell).unbind(1)
        ix = (cell*self.stride).sum(1,keepdim=True)+self.delta
        if self.index is not None:
            ix = self.index[ix]
        w0,w1,w2 = self.signs.unbind(1)
        u = x[:,None]*w0+(1-self.off[:,0])
        v = y[:,None]*w1+(1-self.off[:,1])
        w = z[:,None]*w2+(1-self.off[:,2])
        a,b,c = d.unbind(1)
        # Exact analytic trilinear gradient, including the sign of the viewing
        # direction. A and Q do not need their spatial derivatives.
        wd = ((u*v*w2).view(len(d),count,8)*c[:,None,None]
              +(u*w*w1).view(len(d),count,8)*b[:,None,None]
              +(v*w*w0).view(len(d),count,8)*a[:,None,None])
        corners = self.values.index_select(0,ix.flatten()).view(-1,8,8)
        # Keep full fp32 even on systems configured to use TF32 matrix ops.
        vals = (corners*(u*v*w)[:,:,None]).sum(1).view(len(d),count,8)
        g = -(corners[:,:,1].view(len(d),count,8)*wd).sum(2)
        coeff = t.stack((a*a,b*b,c*c,2*a*b,2*a*c,2*b*c),dim=1)
        q = (vals[:,:,2:]*coeff[:,None]).sum(2)
        return width*t.stack((vals[:,:,0],rate(vals[:,:,1],g,q)),dim=2)

    def prefix(self,rays,width=.25,interval=1.):
        if not math.isfinite(width) or width<=0:
            raise ValueError('Midpoint step must be finite and positive')
        stride = round(interval/width)
        if stride<1 or not math.isclose(stride*width,interval):
            raise ValueError('interval must be a multiple of the step')
        return (-self.optical_depth(rays,width).cumsum(1)[:,stride-1::stride]).exp()

    def prediction(self,rays,width):
        tau = self.optical_depth(rays,width).reshape(len(rays),2,-1,2).sum(2)
        halves = (-tau).exp()
        return t.cat((halves,halves.prod(1,keepdim=True)),dim=1)


def targets(rays):
    y = 1.-rays[:,6:8]
    return t.cat((y,y.prod(1,keepdim=True)),dim=1)[:,:,None]


def project(q):
    # Same spectral box as the GP mixture, in normalized precision units.
    a = q.cpu().numpy()
    w,v = np.linalg.eigh(a[:,UNPACK])
    w = np.clip(w,(ELL/2.)**2,1.)
    m = (v*w[:,None,:]) @ v.transpose(0,2,1)
    q.copy_(t.from_numpy(m[:,PACK[0],PACK[1]]))


def train(args):
    t.manual_seed(25971)
    t.set_num_threads(4)
    start = perf_counter()
    field = Canopy(args.base/'base')
    rays,train_ids,hold = load_chords(args.data/'chords32.f32',field,32768)
    n = field.count
    initial = field.u0
    dev = initial.device
    eye = t.tensor(EYE,device=dev)
    # Common leaf-area prior. Under a locally stationary isotropic GP the
    # entering rate per voxel is phi(u) / (sqrt(2 pi) ell Phi(u)).
    root0 = (pdf(initial)/(math.sqrt(2*math.pi)*ELL*cdf(initial))).sqrt()
    root = root0.clone()
    u = initial.clone()
    q = eye.repeat(n,1)
    fixed = t.tensor([0.,6.,*[v/ELL**2 for v in EYE]],device=dev)
    buffer = fixed.repeat(n+65536,1)
    field2 = LocalModel(field.shape,buffer,field.active)
    def write():
        buffer[:n,0] = root.square()
        buffer[:n,1] = u
        buffer[:n,2:] = q/ELL**2
    weights = t.tensor(WEIGHTS,device=dev)
    log = dict(shape=list(field.shape),train=len(train_ids),holdout=len(hold),nodes=n,
               channels=['A','B'],order=['first_half','second_half','full'],
               units='voxel widths',width=args.width,epochs=args.epochs,
               weights=WEIGHTS,batch=args.batch,accumulate=args.accumulate,stats={})
    args.out.mkdir(parents=True,exist_ok=True)

    @t.no_grad()
    def measure(label):
        write()
        sums = t.zeros(3,3,2,device=dev,dtype=t.float64)
        for ids in hold.split(args.batch):
            r = rays[ids]
            p = field2.prediction(r,args.width)
            truth = targets(r).expand_as(p)
            sums += t.stack(((p-truth).square(),p,truth)).sum(1,dtype=t.float64)
        losses,pred,y = sums/len(hold)
        score = (weights[:,None]*losses).sum(0).tolist()
        if not np.isfinite(score).all():
            raise FloatingPointError(label)
        print(label,'holdout',score,'elapsed',round(perf_counter()-start,2),flush=True)
        log['stats'][label] = dict(weighted_score=score,brier=losses.tolist(),
            prediction=pred.tolist(),target=y.tolist(),seconds=perf_counter()-start)
        (args.out/'fit.json').write_text(json.dumps(log,indent=2,allow_nan=False))

    measure('initial')
    # A and B have disjoint parameter blocks and independent losses. They
    # share minibatches and trilinear lookups but no parameter updates.
    opt = t.optim.Adam([dict(params=[v.requires_grad_()],lr=lr)
                        for v,lr in [(root,.055),(u,.09),(q,.065)]])
    for epoch in range(args.epochs):
        for group in opt.param_groups:
            group['lr'] *= 1. if epoch==0 else .84
        ids = train_ids[t.randperm(len(train_ids),device=dev)]
        for i,chunk in enumerate(ids.split(args.batch*args.accumulate)):
            opt.zero_grad(set_to_none=True)
            with t.no_grad():
                write()
            buffer.requires_grad_(True)
            for batch in chunk.split(args.batch):
                r = rays[batch]
                p = field2.prediction(r,args.width)
                loss = ((p-targets(r)).square()*weights[:,None]).sum()/len(chunk)
                loss.backward()
            buffer.requires_grad_(False)
            grad = buffer.grad[:n]
            buffer.grad = None
            prior = (.004*(root-root0).square().mean()+.001*(u-initial).square().mean()
                     +.0005*(q-eye).square().sum()/n)
            ((grad[:,0]*root.square()+grad[:,1]*u).sum()+
                (grad[:,2:]*q).sum()/ELL**2+prior).backward()
            opt.step()
            with t.no_grad():
                root.clamp_(.001,3.)
                u.clamp_(-5.,5.)
                project(q)
            if i==0:
                print('First block complete',round(perf_counter()-start,2),flush=True)
        measure('epoch-'+str(epoch+1))
    field2.export(args.out)
    print('Finished in',round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'visibility-fit-196')
    p.add_argument('--data',type=Path,default=ROOT/'joint-normal-196')
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--width',type=float,default=.25)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--accumulate',type=int,default=96)
    p.add_argument('--epochs',type=int,default=5)
    args = p.parse_args()
    if (min(args.epochs,args.batch,args.accumulate)<1 or not 0<args.width<=4.
            or not math.isclose(round(4/args.width)*args.width,4.)):
        p.error('Positive epochs and batch sizes and a midpoint step dividing 4 required')
    train(args)
