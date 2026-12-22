"""Cross-cell first-passage fitting with a proper Brier loss on complete flights.

One field per resolution, shared across positions, directions and segment lengths.
The only supervision for the optimization is the CT clear/blocked indicator.
No pixel coordinates, RGB images or reference normals enter the loss.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from Fields import local, export, META, OUT
from Line import clear

MODES = {'macro':0,'single':1,'fixed':2,'dual':2,'signed':3,'mix':1,'mixdual':2,
         'free':3,'folded':4,'positive':3,'absfit':4,'four':5}
DEFAULT = ('macro','single','fixed','dual','free','signed','mix','mixdual')


def grid_setup(method,n):
    mode=MODES[method]
    kind=('macro','single','dual','dual','dual','dual')[mode]
    start=torch.from_numpy(local(kind,n)).cuda()
    num=2 if method in ('mix','mixdual') else 1
    # Optimize u, angle and log lengths. Positive diagonal precision matrices
    # are reconstructed at nodes before the trilinear interpolation.
    ell=torch.tensor(META[f'{kind}-{n}']['lengths_ct_xyz'],device='cuda')
    base=torch.cat((ell,ell*(16. if mode>=2 else 1.)))
    start[...,2:]=torch.log(torch.rsqrt(start[...,2:])/base)
    if method=='four':
        # Retain the local 1x and 16x solution and introduce two initially
        # weak lobes at 4x and 64x. All four diagonal Q's then evolve freely.
        start=torch.stack((start,start))
        start[1,...,:2]=.22
        base=torch.stack((torch.cat((ell,ell*4.)),torch.cat((ell*16.,ell*64.))))
        return start.unsqueeze(0).clone(),start,base
    init=start.unsqueeze(0).repeat(num,1,1,1,1)
    if num==2:
        init[0,...,0]+=.55
        init[1,...,0]-=.55
        init[0,...,2:]+=.15
        init[1,...,2:]-=.15
    if method in ('signed','folded'):
        # A negative long loading on alternating bands gives the solver a
        # starting basin with genuine negative cross-location covariances.
        phase=torch.arange(n+1,device='cuda')*(4.*math.pi/n)
        init[...,1]*=torch.where(torch.cos(phase)[:,None,None]>=0,1.,-1.)
    return init,start,base


def decode(latent,base,method):
    if method=='four':
        q=torch.exp(-2*latent[...,2:])/(base[:,None,None,None,:]**2)
        return torch.cat((latent[...,:2],q),-1)
    u=latent[...,:1]
    if MODES[method]<2:
        angle=torch.zeros_like(u)
    elif method=='fixed':
        angle=torch.full_like(u,math.pi/4)
    else:
        angle=latent[...,1:2]
    qs=torch.exp(-2*latent[...,2:5])/(base[:3]**2)
    if method=='fixed':
        ql=qs/256.
    elif MODES[method]<2:
        ql=qs
    else:
        ql=torch.exp(-2*latent[...,5:])/(base[3:]**2)
    return torch.cat((u,angle,qs,ql),-1)


def prior(latent,origin):
    # Weak shrinkage to the local pore estimate for directions with few hits.
    # No penalty on long-load sign.
    return ((latent[...,0]-origin[...,0])**2).mean()+.5*((latent[...,2:]-origin[...,2:])**2).mean()


def project(latent,method):
    latent[...,0].clamp_(-2.97,2.97)
    signed=MODES[method] in (3,4) and method!='positive'
    latent[...,1].clamp_(-1.42 if signed else 0.,1.42)
    if method=='four':
        latent[:,1,...,0].clamp_(0.,1.42)
    latent[...,2:].clamp_(math.log(.5),math.log(4.))


def paired_loss(prob,rays):
    # Product of independent residuals. Squaring an MC average would add a
    # model-dependent variance penalty and bias the optimum.
    target=(rays[:,7]>rays[:,6]).float()
    e=.5*(prob[:,0]+prob[:,1])-target
    f=.5*(prob[:,2]+prob[:,3])-target
    return (e*f).mean()


def crop(rays,n,horizon):
    if horizon=='all':
        return rays
    sample=rays.clone()
    if horizon=='cell':
        # Stop strictly before the first coarse grid face along this direction.
        shift=sample[:,:3]*(n/500.)
        d=sample[:,3:6]
        edge=torch.where(d>0.,torch.floor(shift)+1.,torch.ceil(shift)-1.)
        # A ray parallel to a face never exits through it, even on grid lines.
        distance=torch.where(d==0.,torch.inf,(edge-shift)/d).amin(dim=1)*(500./n)
        sample[:,6]=torch.minimum(sample[:,6],distance*.99999)
    else:
        sample[:,6].clamp_max_(float(horizon))
    return sample


def sample_batch(data,batch,gen,groups):
    # Replace one quarter of a batch by four independent (axis,lag) groups.
    # Each group has two i.i.d. halves with independently sampled CT offsets.
    count=0 if groups is None else batch//4
    idx=torch.randint(len(data),(batch-count,),generator=gen,device='cuda')
    rays=data.index_select(0,idx)
    if not count: return rays
    g=torch.randint(len(groups),(4,1),generator=gen,device='cuda')
    row=torch.randint(groups.shape[1],(4,count//4),generator=gen,device='cuda')
    return torch.cat((rays,groups[g,row].view(-1,8)),dim=0)


def group_loss(estimate,rays):
    count=len(rays)//4
    prob=estimate[-count:].mean(1)
    y=(rays[-count:,7]>rays[-count:,6]).float()
    a,b=(prob-y).view(4,2,-1).mean(2).unbind(1)
    return (a*b).mean()


def fit(args,train,n,method,groups=None):
    tag=f'{method}-{n}'
    folder=OUT/args.run
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/tag
    init,origin,base=grid_setup(method,n)
    project(init,method)
    latent=init.requires_grad_()
    opt=torch.optim.Adam([latent],lr=args.lr,fused=True)
    rng=np.random.default_rng(args.seed)
    # The data order, computed independently of the model and its MC draws,
    # is identical for all methods at a given budget.
    gen=torch.Generator(device='cuda').manual_seed(args.seed)
    data=crop(train,n,args.horizon)
    errors=[]
    t0=time.perf_counter()
    chunk=[]
    total=args.steps
    freeze_mean=args.hold_u
    for j in range(total):
        lr=args.lr*(.07+.93*.5*(1.+math.cos(math.pi*j/total)))
        opt.param_groups[0]['lr']=lr
        rays=sample_batch(data,args.batch,gen,groups)
        seeds=rng.integers(1,2**32,size=2)
        opt.zero_grad(set_to_none=True)
        grids=decode(latent,base,method)
        estimate=sum(clear(g,rays,MODES[method],int(s),args.step)
                     for g,s in zip(grids,seeds))/len(grids)
        loss=paired_loss(estimate,rays)
        loss_reg=loss+args.reg*prior(latent,origin)
        if groups is not None and args.moment:
            loss_reg=loss_reg+args.moment*group_loss(estimate,rays)
        loss_reg.backward()
        if freeze_mean:
            if method=='four': latent.grad[:,0,...,0].zero_()
            else: latent.grad[...,0].zero_()
        opt.step()
        with torch.no_grad():
            project(latent,method)
        chunk.append(loss.detach())
        if (j+1)%200==0 or j+1==total or j==0:
            errors.append((j+1,torch.stack(chunk).mean().item()))
            if not np.isfinite(errors[-1][1]):
                raise FloatingPointError('Non-finite loss. Check the field envelope or the white-noise buffer.')
            chunk=[]
            print(args.run,tag,j+1,round(errors[-1][1],6),'seconds',round(time.perf_counter()-t0,1),flush=True)
    elapsed=time.perf_counter()-t0
    grids=decode(latent.detach(),base,method).cpu().numpy()
    meta=dict(tag=tag,n=n,mode=MODES[method],method=method,seed=args.seed,regularization=args.reg,
              training_sec=elapsed,mc_step=args.step,history=errors,iterations=total,lr=args.lr,
              batch=args.batch,horizon=args.horizon,training_file=args.training_file,
              axis_groups=groups is not None,moment=args.moment,
              hold_u=args.hold_u,num_components=len(grids),
              angle_range=[float(grids[...,1].min()),float(grids[...,1].max())],
              mean_long_share=float(np.mean(np.sin(grids[...,1])**2)),
              u_std=float(grids[...,0].std()),grid_stats=[])
    if method=='four':
        meta['u_std']=float(grids[:,0,...,0].std())
        meta['mean_long_share']=float(np.mean(np.sin(grids[:,0,...,1])**2))
    for i,g in enumerate(grids):
        if MODES[method]>=4: continue  # post-interpolation fold and four lobes are offline controls
        name=tag if len(grids)==1 else f'{method}{i}-{n}'
        meta['grid_stats'].append(export(g,folder/f'{name}.gpis'))
    np.savez_compressed(p.with_suffix('.npz'),grids=grids)
    p.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='full')
    p.add_argument('--levels',nargs='+',type=int,choices=[8,16,32],default=[16,8,32])
    p.add_argument('--methods',nargs='+',choices=MODES,default=DEFAULT)
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--step',type=float,default=.8,help='Probe step relative to short lattice spacing, capped by cell size')
    p.add_argument('--seed',type=int,default=17017)
    p.add_argument('--training-file',default='train.npy')
    p.add_argument('--lr',type=float,default=.032)
    p.add_argument('--reg',type=float,default=.0007)
    p.add_argument('--horizon',default='all',help='all, cell, or a length in um')
    p.add_argument('--hold-u',action='store_true')
    p.add_argument('--axis-groups',action='store_true',help='Use axis groups in a quarter of each training batch')
    p.add_argument('--moment',type=float,default=0.,help='Extra weight on the axis-group mean loss')
    args=p.parse_args()
    if (min(args.steps,args.batch,args.step,args.lr)<=0 or args.reg<0 or
            (args.horizon not in ('all','cell') and not float(args.horizon)>0)):
        p.error('Invalid fitting controls')
    if args.moment<0 or (args.moment and not args.axis_groups):
        p.error('A positive moment weight requires --axis-groups')
    if args.axis_groups and (args.batch%32 or args.horizon!='all'):
        p.error('Use a batch divisible by 32 and full flights for the axis-group comparison')
    data=torch.from_numpy(np.load(OUT/args.training_file)).cuda()
    groups=torch.from_numpy(np.load(OUT/'groups.npy')).cuda() if args.axis_groups else None
    for n in args.levels:
        for method in args.methods:
            fit(args,data,n,method,groups)


if __name__=='__main__':
    main()
