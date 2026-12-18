"""Refine fixed-length clouds on random through-rays, without using a camera image.

The loss uses smooth first passage at short knots. Falcor evaluates
the resulting fields independently, including cubic roots and conditioned bounces.
"""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from BakeSpatialCloud import OUTPUT, write_cloud
from PrepareTwoScaleCloud import ASSETS, BIN, EXTINCTION, H, ORIGIN, compile_reader
from ProbeSpatialCloud import SPACINGS, jets


def density_grid(device, source, folder):
    asset = ASSETS/("SunriseClouds.vdb" if source == "filtered" else "phase/raw.vdb")
    if source == "raw" and not asset.exists():
        asset = ASSETS/"two-scale/raw.vdb"
    dims = (573,101,525)
    # The reader verifies the world origin, grid transform and background.
    reader = compile_reader(folder.resolve())
    env = os.environ.copy()
    env["PATH"] = str(BIN)+os.pathsep+env["PATH"]
    raw = subprocess.check_output([reader,asset,*map(str,dims)],env=env)
    a = np.frombuffer(raw,dtype='<f4').reshape(1,1,*dims[::-1])
    return torch.tensor(a,device=device)


def noise_bank(length, size, delta, ell, device, spacing="shared"):
    if spacing != "shared":
        ratio = round(.5*ell/delta)
        if not math.isclose(ratio*delta, .5*ell, rel_tol=1e-6):
            raise ValueError("Long lattice spacing must be an integer multiple of the short spacing")
        # The long basis uses only one coefficient every ratio short knots.
        # Project unit values first, then mix at each short knot in the loss.
        basis = jets(ratio, device, spacing, length)[:, :length].contiguous()
        return torch.randn(size, len(basis), device=device) @ basis
    # The unit-amplitude convolution in LatticeNoise.slang at integer knots.
    radius = math.ceil(3*ell/delta)
    x = torch.arange(-radius,radius+1,device=device)*(delta/ell)
    s = ((3-x.abs())*2).clamp(0,1)
    weights = .893243842*math.sqrt(delta/ell)*torch.exp(-x.square())*s*s*(3-2*s)
    # FFT convolution with independent padding on both sides of every path.
    n = 1 << (length+2*radius-1).bit_length()
    z = torch.randn(size,n,device=device)
    a = torch.fft.irfft(torch.fft.rfft(z)*torch.fft.rfft(weights,n=n),n=n)
    return a[:,2*radius:2*radius+length].contiguous()


def trilinear(grid, coords):
    return F.grid_sample(grid,coords[None,None],mode='bilinear',align_corners=True)[0,:,0]


def ray_batch(count, lower, upper, steps, delta, density, norm, origin):
    # Hit the volume from all directions. The random points used to select
    # lines lie strictly inside the region, with no camera-specific samples.
    device = lower.device
    p = lower+(upper-lower)*(.05+.90*torch.rand((count,3),device=device))
    d = F.normalize(torch.randn((count,3),device=device),dim=1)
    a, b = (lower-p)/d, (upper-p)/d
    begin = torch.minimum(a,b).amax(1)
    end = torch.maximum(a,b).amin(1)
    distance = (end-begin).clamp_min(0.)
    t = torch.minimum(distance[:,None],steps[None,:])
    world = p[:,None]+(begin[:,None]+t)[:,:,None]*d[:,None]
    raw = trilinear(density,(world-origin)*norm-1)[0].clamp_min(0.)
    # Integrate the fine trilinear density using the trapezoidal rule.
    optical = .5*EXTINCTION*(raw[:,1:]+raw[:,:-1])*torch.diff(t,dim=1)
    target = torch.exp(-optical.reshape(count,-1,8).sum(-1).cumsum(-1))
    # Every 8th knot contributes, with the last entry of short rays clipped
    # to their box exit. Repeated padded samples must not contribute.
    valid = steps[:-1:8][None,:] < distance[:,None]
    idx = valid.sum(-1).clamp_min(1)-1
    weight = .75*valid.float()/valid.sum(-1,keepdim=True).clamp_min(1)
    weight.scatter_add_(1,idx[:,None],torch.full((count,1),.25,device=device))
    coords = (2*(world[:,1:]-lower)/(upper-lower)-1).clamp(-1,1)
    return coords,target,weight,(steps[1:][None,:] > distance[:,None])


def local_samples(source, device):
    from FitTwoScaleCloud import read, delta, ROOT
    paths,shape,_,_ = read(ROOT,source+"_16.npz")
    mask = (paths[:,:,0,-1]>.05)&(paths[:,:,0,-1]<.95)
    idx = np.argwhere(mask.reshape(*shape,3))
    center = torch.tensor(idx[:,[2,1,0]]+1,device=device,dtype=torch.float32)
    direction = torch.tensor(np.eye(3)[idx[:,3]],device=device,dtype=torch.float32)
    target = torch.tensor(delta(paths)[mask],device=device,dtype=torch.float32)
    return center,direction,target


def local_loss(grid, bank, probes, generator):
    # A transverse sample keeps the same noise and offset through both halves.
    # Each group uses transverse cell centers from the training reference.
    centers,axes,target = probes
    n, draws = 128, 256
    device=grid.device
    pick=torch.randint(len(target),(n,),generator=generator,device=device)
    center,axis=centers[pick,None],axes[pick,None]
    offset=(torch.randint(16,(n,draws,3),generator=generator,device=device)+.5)/16.-.5
    p = center+offset*(1.-axis)
    dims=torch.tensor(grid.shape[:1:-1],device=device)-1
    coords=2*torch.stack((p-.5*axis,p,p+.5*axis),2)/dims-1
    endpoints=F.grid_sample(grid,coords[None],align_corners=True)[0]
    interp=torch.arange(16,device=device)/16.
    halves=torch.lerp(endpoints[...,:2,None],endpoints[...,1:,None],interp)
    u,theta=torch.cat((halves.flatten(-2),endpoints[...,2:]),-1)
    idx=torch.randint(len(bank[0]),(n,draws),device=device,generator=generator)
    field=u+theta.cos()*bank[0][:,:33][idx]+theta.sin()*bank[1][:,:33][idx]
    # Estimate the positive-start survival ratio independently for each
    # transverse ray, using the known marginal positive probability.
    a,b = field[...,:17].amin(-1), field[...,16:].amin(-1)
    wa = torch.special.ndtr(u[...,0]).reciprocal()
    wm = torch.special.ndtr(u[...,16]).reciprocal()
    wb = torch.special.ndtr(u[...,32]).reciprocal()
    def avg(v):
        return v.view(n,2,-1).mean(-1)

    def product(x,y):
        # E[x]E[y] needs independent transverse positions and noise draws.
        # Use all off-diagonal pairs within each of the two loss groups.
        count = draws//2
        return (count*avg(x)*avg(y)-avg(x*y))/(count-1)

    sa,sb,sab = (torch.sigmoid(t/.075) for t in (a,b,torch.minimum(a,b)))
    d1=product(sa*wa,sb*wm)
    d2=product(sb*wb,sa*wm)
    residual=.5*(avg(sab*(wa+wb))-d1-d2)-target[pick,None]
    return (residual[:,0]*residual[:,1]).mean()


def refine(mode, args, density):
    device=density.device
    torch.manual_seed(237181)
    with np.load(args.folder/(mode+".npz")) as npz:
        initial = torch.tensor(np.stack([npz["u"],npz["theta"]]),device=device)
        origin = npz["origin_xyz"]
        spacing, short, long, amplitude = (float(npz[k]) for k in ("spacing","ell_short","ell_long","amplitude"))
    delta = .5*short
    lower = torch.tensor(origin,device=device)
    extent = spacing*(np.array(initial.shape[:0:-1])-1)
    upper = lower+torch.tensor(extent,device=device,dtype=torch.float32)
    length = 8*math.ceil(np.linalg.norm(extent)/(8*delta))
    steps = torch.arange(length+1,device=device)*delta
    norm = 2./(H*(torch.tensor(density.shape[:1:-1],device=device)-1))
    raw_origin = torch.tensor(ORIGIN,device=device)
    # Local segments begin at knot zero. Through-ray targets start at the
    # first positive distance. Align their long-grid phase to the box entry.
    # The original shared bank is stationary under integer knot shifts.
    phase = int(args.spacing != "shared")
    bank = [noise_bank(length+phase,args.bank,delta,short,device),
            noise_bank(length+phase,args.bank,delta,long,device,args.spacing)]
    rays_bank = [b[:, phase:] for b in bank]
    if args.joint:
        probes = local_samples(args.source,device)
        local_rng = torch.Generator(device=device).manual_seed(575817)
    # Freeze the outer layer at u=4, with the initial angle. Constrain both
    # parameters on interior nodes, and keep a weak prior to the block fit.
    u,theta = (t.clone().requires_grad_(True) for t in initial)
    params = [{"params":[u],"lr":.045}]
    if mode=="pair":
        params.append({"params":[theta],"lr":.022})
    else:
        theta.requires_grad_(False)
    opt = torch.optim.Adam(params)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.iterations,eta_min=.003)
    inside = torch.zeros_like(u,dtype=torch.bool)
    inside[1:-1,1:-1,1:-1]=True
    start = time.perf_counter()
    history = []
    losses = []
    for it in range(args.iterations):
        coords,target,weight,outside = ray_batch(args.rays,lower,upper,steps,delta,density,norm,raw_origin)
        grid = torch.stack([u,theta])[None]
        mean,angle = trilinear(grid,coords)
        ids = torch.randint(args.bank,(args.rays,args.samples),device=device)
        g = (mean[:,None]+angle.cos()[:,None]*rays_bank[0][ids]+angle.sin()[:,None]*rays_bank[1][ids])
        g = g.masked_fill(outside[:,None],10.)
        # Minima retain the same two Gaussian trajectories across voxel faces.
        minimum = g.reshape(args.rays,args.samples,-1,8).amin(-1).cummin(-1).values
        survival = torch.sigmoid(minimum/.075)
        # Cross-products over distinct draws remove the Monte Carlo variance
        # term of an ordinary squared sample mean.
        residual = survival-target[:,None]
        expected = (residual.sum(1).square()-residual.square().sum(1))/(args.samples*(args.samples-1))
        data_loss = (weight*expected).sum(1).mean()
        prior = .001*(u-initial[0]).square().mean()+.002*(theta-initial[1]).square().mean()
        loss = data_loss+prior
        if args.joint:
            local = local_loss(grid,bank,probes,local_rng)
            loss = loss + 2.*local
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        with torch.no_grad():
            u.clamp_(-1.5,4.)
            theta.clamp_(0.,math.asin(math.sqrt(.9)))
            u[~inside]=initial[0][~inside]
            theta[~inside]=initial[1][~inside]
        losses.append(torch.stack((data_loss.detach(),local.detach() if args.joint else data_loss.new_zeros(()))))
        if (it+1)%50==0 or it+1==args.iterations:
            score, local_score = torch.stack(losses).mean(0).tolist()
            history.append({"step":it+1,"smooth_mse":score})
            if args.joint:
                history[-1]["smooth_D_mse"]=local_score
            print(mode, it+1,score, f"{time.perf_counter()-start:.1f}s",flush=True)
            losses=[]
    name=mode+("_joint" if args.joint else "_fit")
    if args.spacing != "shared":
        name += "_" + args.spacing
    write_cloud(args.folder/name,u.detach().cpu().numpy(),theta.detach().cpu().numpy(),
                origin,spacing,short,long,amplitude)
    (args.folder/(name+".json")).write_text(json.dumps(dict(history=history,bank=args.bank,
        rays=args.rays,samples=args.samples,iterations=args.iterations,source=args.source,joint=args.joint,
        spacing=args.spacing),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",choices=("filtered","raw"),default="filtered")
    p.add_argument("--folder",type=Path)
    p.add_argument("--modes",nargs="+",choices=("single","constant","pair"),default=("single","constant","pair"))
    p.add_argument("--iterations",type=int,default=400)
    p.add_argument("--joint",action="store_true",help="Add the local correlation error to the through-ray loss")
    p.add_argument("--spacing",choices=SPACINGS,default="shared")
    p.add_argument("--bank",type=int,default=8192)
    p.add_argument("--rays",type=int,default=128)
    p.add_argument("--samples",type=int,default=24)
    args=p.parse_args()
    if min(args.rays,args.iterations,args.bank)<1 or args.samples<2:
        p.error("Expected positive sizes and at least two samples")
    if args.folder is None:
        args.folder=OUTPUT if args.source=="filtered" else OUTPUT/"raw"
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    density=density_grid("cuda" if torch.cuda.is_available() else "cpu",args.source,args.folder)
    for mode in args.modes:
        refine(mode,args,density)
