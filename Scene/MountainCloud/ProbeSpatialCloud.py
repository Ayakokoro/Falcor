"""Test local two-segment transmission after trilinear cloud reconstruction.

This offline probe uses knot-aligned, positive-side starts, the two actual
lattice stencils and exact cubic extrema. It does not apply the GPU band.
"""
import argparse
import csv
from pathlib import Path
import math
import numpy as np
import torch
import torch.nn.functional as F
from BakeSpatialCloud import OUTPUT, ROOT
from FitTwoScaleCloud import delta, read


SPACINGS = ("shared", "separate", "cached")


def jets(ratio, device, spacing="shared", length=33):
    """Linear maps from white noise to values and slopes at consecutive short knots.

    Both output slopes and Hermite endpoint tangents use the short-knot
    coordinate. Interpolate the unit long component before spatial mixing.
    """
    if spacing not in SPACINGS or ratio < 1 or length < 1:
        raise ValueError("Invalid lattice specification")
    stride = 1 if spacing == "shared" else ratio
    last = ((length - 1 + stride - 1) // stride) * stride
    cached = spacing == "cached" and stride > 1
    t = (torch.arange(0, last+1, stride, device=device, dtype=torch.float64) if cached
         else torch.arange(length, device=device, dtype=torch.float64))
    i = torch.arange(-6*ratio, last+6*ratio+1, stride, device=device)
    dx = .5/ratio
    x = dx*(t[None]-i[:,None])
    q = (2.*(3.-x.abs())).clamp(0.,1.)
    w = .893243842*math.sqrt(stride*dx)*torch.exp(-x.square())
    val = w*q*q*(3-2*q)
    slope = dx*(-2*x*val-12.*w*x.sign()*q*(1.-q))
    if cached:
        # Interpolation is linear, so it can be applied to the stencil
        # columns before projecting the random coefficients.
        k = torch.arange(length, device=device)
        lo = k // stride
        hi = (lo + 1).clamp_max(val.shape[1]-1)
        s = (k % stride).double() / stride
        y = val[:, lo]
        diff = val[:, hi] - y
        a, b = slope[:, lo]*stride, slope[:, hi]*stride
        c = 3*diff - 2*a - b
        d = a + b - 2*diff
        val = ((d*s+c)*s+a)*s+y
        slope = ((3*d*s+2*c)*s+a)/stride
    return torch.cat((val,slope),1).float()


def survives(y, slope):
    # Positive endpoints do not exclude two internal crossings.
    a,b = y[...,:-1], slope[...,:-1]
    change = y[...,1:]-a
    c = 3*change-2*b-slope[...,1:]
    d = b+slope[...,1:]-2*change
    disc = c*c-3*d*b
    r = disc.clamp_min(0.).sqrt()
    z = torch.where(c>=0,-b/(c+r),(-c+r)/(3*d))
    below = (disc>0)&(z>0)&(z<1)&((((d*z+c)*z+b)*z+a)<=0)
    return (y.amin(-1)>0)&~below.any(-1)


def probe(grid, blocks, jac, draws):
    device=grid.device
    # Sample the same 32x32 Gauss points used for the VDB reference,
    # independently with replacement, on the two transverse axes.
    axis = F.one_hot(blocks[:,3],3).float()[:,None,:]
    center = (blocks[:,[2,1,0]]+1).float()[:,None,:]
    dims = torch.tensor(grid.shape[:1:-1],device=device)-1
    j = torch.randint(32,(len(blocks),draws,3),device=device)
    offset = ((j//2)+.5+((j%2)-.5)/math.sqrt(3.))/16.-.5
    middle = center+(1.-axis)*offset
    points = torch.stack((middle-.5*axis,middle,middle+.5*axis),2)
    # Each half stays inside one interpolation cell along the ray.
    p = F.grid_sample(grid,(2*points/dims-1)[None],align_corners=True)[0]
    t = torch.arange(17,device=device)/16.
    k = [torch.randn(len(blocks),draws,len(a),device=device)@a for a in jac]
    events = []
    for h in (0,1):
        u,angle = torch.lerp(p[...,h,None],p[...,h+1,None],t)
        du,da = (p[...,h+1,None]-p[...,h,None])/16.
        sn,cs = torch.sin(angle),torch.cos(angle)
        (x,dx),(y,dy) = [(v[...,16*h:16*h+17],v[...,33+16*h:50+16*h]) for v in k]
        field = u+cs*x+sn*y
        slope = du+cs*dx+sn*dy+da*(cs*y-sn*x)
        events.append(survives(field,slope))
    # For each transverse position, positive-start survival is the probability
    # of staying positive divided by the probability of starting positive.
    # Both halves sharing a ray are evaluated with the same random field.
    sn,cs = torch.sin(p[1]),torch.cos(p[1])
    sd = (cs.square()*jac[0][:,0].square().sum()+sn.square()*jac[1][:,0].square().sum()).sqrt()
    w0,wm,w1 = torch.special.ndtr(p[0]/sd).reciprocal().unbind(-1)
    a,b = events
    both = a&b
    return torch.stack((w0*a, wm*b, w0*both, w1*b, wm*a, w1*both),-1).mean(1)


def evaluate(path, blocks, truth, n, device, spacing="shared"):
    torch.manual_seed(9342023)
    with np.load(path) as data:
        assert np.isclose(data["spacing"],16*data["ell_short"]) and np.isclose(data["ell_long"],data["spacing"])
        grid = torch.tensor(np.stack([data["u"],data["theta"]]),device=device)[None]
    jac = [jets(1,device),jets(16,device,spacing)]
    samples=[]
    for part in blocks.split(64):
        # Four independent estimates per axis and block.
        reps = torch.stack([probe(grid,part,jac,n//4) for _ in range(4)])
        samples.append(reps.cpu().numpy())
    ab = np.concatenate(samples,axis=1).reshape(4,len(blocks),2,3)
    # Multiply estimates from independent groups, then use two independent
    # estimates of D for an unbiased squared-error estimate.
    a,b,c = np.moveaxis(ab,-1,0)
    raw = c-a*b[[1,0,3,2]]
    est = raw.reshape(2,2,len(blocks),2).mean(1)
    def stats(x,y):
        err = x-y[None]
        return 100.*float(x.mean()),100.*math.sqrt(max(0.,float((err[0]*err[1]).mean())))
    dm,rmse = stats(est,truth[:,None])
    if not np.isfinite(ab).all():
        raise ValueError("Invalid probe estimates")
    return dict(model=path.stem,draws=n,pairs=len(blocks),D_ref_pp=100*truth.mean(),D_pp=dm,D_rmse_pp=rmse,
                D_forward_pp=100*est[...,0].mean(),D_reverse_pp=100*est[...,1].mean())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--draws",type=int,default=4096)
    parser.add_argument("--source",choices=("filtered","raw"),default="filtered")
    parser.add_argument("--spacing", choices=SPACINGS, default="shared")
    parser.add_argument("--modes", nargs="+", help="Baked grid stems, e.g. pair_joint pair_joint_cached")
    parser.add_argument("--output", type=Path, help="Destination CSV path")
    args=parser.parse_args()
    if args.folder is None:
        args.folder=OUTPUT if args.source=="filtered" else OUTPUT/"raw"
    if args.draws<4 or args.draws%4:
        parser.error("draws must be divisible by 4")
    train,shape,_,_ = read(ROOT,args.source+"_16.npz")
    ref=read(ROOT,args.source+"_ref.npz")[0]
    mask=(train[:,:,0,-1]>.05)&(train[:,:,0,-1]<.95)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    blocks=torch.tensor(np.argwhere(mask.reshape(*shape,3)),device=device,dtype=torch.long)
    truth=delta(ref)[mask]
    rows=[]
    suffix = "" if args.spacing == "shared" else "_" + args.spacing
    defaults = ("single", "constant", "pair") + tuple(
        mode + variant + suffix for variant in ("_fit", "_joint") for mode in ("single", "constant", "pair"))
    for name in args.modes or defaults:
        if not (args.folder/(name+".npz")).exists():
            if args.modes:
                parser.error(f"No baked cloud grid {name}.npz under {args.folder}")
            continue
        result=evaluate(args.folder/(name+".npz"),blocks,truth,args.draws,device,args.spacing)
        print(result,flush=True)
        rows.append(result)
    if not rows:
        parser.error(f"No baked cloud grids in {args.folder}")
    dest = args.output or args.folder/("probe"+suffix+".csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
