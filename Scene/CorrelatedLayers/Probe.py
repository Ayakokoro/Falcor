"""Independent continuous-convolution visibility check on held-out asset tiles.

Read the exact GPS1 textures directly. Crop XY per slab around the bundle
of camera rays, so the 1709 x 737 x 1173 dragon need not be expanded.
Use a pivoted covariance factor on the ray, integrate the first (positive)
column analytically, and compare two nested sets of visibility probes.
"""
import argparse
import ctypes
import json
import math
import struct
import time
import numpy as np
from scipy.special import ndtr, log_ndtr
from scipy.signal import find_peaks
from scipy.stats import qmc

from Fields import OUT, ROOT
from Patches import select, MODELS

CAMERAS={
    "DragonGPIS":((-1.,1.,3.),(0.,.4,0.),45.),
    "ChessSet":((-1.4,2.35,4.5),(.1,.45,0.),25.),
    "Statue":((.65,1.435066223,4.5),(.45,.8,0.),48.),
    "CoffeeMug":((0.,1.1,3.3),(.1,1.1,0.),45.),
}
CORNERS=(np.arange(8)[:,None]>>np.arange(3))&1


def camera(patch,coords):
    pos,target,fov=CAMERAS[patch["scene"]]
    eye=np.asarray(pos)
    forward=np.asarray(target)-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,1.,0.])
    right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    xy=(coords-.5*np.array([patch["width"],patch["height"]]))*(2.*math.tan(math.radians(fov*.5))/patch["width"])
    direction=forward+xy@np.stack([right,down])
    return eye,direction/np.linalg.norm(direction,axis=1,keepdims=True)


def read_objects(patch):
    codec=ctypes.CDLL(str(ROOT/"build/windows-vs2022/bin/Release/blosc.dll"))
    decode=codec.blosc_decompress_ctx
    decode.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    decode.restype=ctypes.c_int
    # The tent filter can extend half a pixel outside the selected block.
    corners=CORNERS[:4,:2]*(patch["size"]+1)+[patch["x"]-.5,patch["y"]-.5]
    eye,d=camera(patch,corners)
    assert (d[:,2]<0.).all()
    name=patch["scene"]
    objects=[]
    with (ROOT/f"Scene/{name}/{name}.gpis").open("rb") as file:
        magic,n,_=struct.unpack("<IIf",file.read(12))
        assert magic==0x31535047
        for _ in range(n):
            h=struct.unpack("<9I11fI",file.read(84))
            p=(eye-h[9:12])/h[12]
            nz=h[2]
            xy=p[:2]+(np.arange(nz)[:,None,None]-p[2])*(d[None,:,:2]/d[None,:,2:3])
            margin=np.ceil(np.abs(d[:,:2]/d[:,2:]).max(axis=0)).astype(int)+2
            a=np.floor(xy.min(axis=1)).astype(int)-margin
            b=np.ceil(xy.max(axis=1)).astype(int)+margin+1
            grids=[]
            for ch in range(3):
                nx,ny,depth=h[ch*3:ch*3+3]
                dim=np.array([nx,ny])
                if depth==1:
                    lo=np.zeros((1,2),dtype=int)
                    w,v=nx,ny
                else:
                    w,v=np.minimum((b-a).max(axis=0),dim)
                    lo=np.clip(a,0,dim-[w,v])
                data=np.empty((depth,v,w),dtype="<f4" if ch else "<f2")
                for start in range(0,depth,8):
                    size,=struct.unpack("<I",file.read(4))
                    src=file.read(size)
                    slab=np.empty((min(depth-start,8),ny,nx),dtype=data.dtype)
                    if len(src)!=size or decode(src,slab.ctypes.data,slab.nbytes,2)!=slab.nbytes:
                        raise ValueError("Invalid GPS1 slab")
                    for j,plane in enumerate(slab):
                        x,y=lo[start+j]
                        data[start+j]=plane[y:y+v,x:x+w]
                grids.append((data,lo,np.array([nx,ny,depth])))
            objects.append((np.array(h[:3]),p,h[12],h[13],grids))
        assert not file.read(1)
    return objects


def pieces(obj,d):
    shape,p,voxel,min_ell,grids=obj
    with np.errstate(divide="ignore"):
        box=np.stack([-p,shape-1-p])/d
    near=max(0.,box.min(axis=0).max())
    far=box.max(axis=0).min()
    if not far>near:
        return None
    cuts=[np.array([near,far])]
    for axis in range(3):
        if abs(d[axis])<1.e-15:
            continue
        t=(np.arange(1,shape[axis]-1)-p[axis])/d[axis]
        cuts.append(t[(t>near)&(t<far)])
    t=np.unique(np.concatenate(cuts))
    cell=np.clip(np.floor(p+.5*(t[1:]+t[:-1])[:,None]*d).astype(int),0,shape-2)
    index=cell[:,None,:]+CORNERS
    def fetch(data,lo,dim):
        x,y,z=np.moveaxis(np.minimum(index,dim-1),2,0)
        x,y=x-lo[z,0],y-lo[z,1]
        if x.min()<0 or y.min()<0 or x.max()>=data.shape[2] or y.max()>=data.shape[1]:
            raise ValueError("Bundle outside decoded crop")
        return data[z,y,x].astype(float)
    nodes=np.stack([fetch(*g) for g in grids],axis=-1)
    # Keep the whole cell if any corner can enter the 7 sigma band.
    active=(nodes[:,:,0]-7.*np.maximum(nodes[:,:,1],1.e-12)).min(axis=1)<=0.
    if not active.any():
        return None
    first=np.clip(p+t[0]*d-cell[0],0.,1.)
    mu,sd,_=np.where(CORNERS,first,1.-first).prod(axis=-1)@nodes[0]
    entry_z=mu/max(1.e-12,sd)
    return t[:-1][active], np.diff(t)[active], nodes[active], p-cell[active], d, voxel, min_ell, active.all(), entry_z


def along(seg,refine,profile=False):
    start,width,nodes,offset,d,h,ell_min,all_active,entry=seg
    # Every voxel boundary is probed. Even at the smallest ell the
    # maximum gap is at most 0.25/refine ell.
    sub=max(4,2*math.ceil(2*math.sqrt(3.)*h/ell_min))*refine
    t=start[:,None]+width[:,None]*np.linspace(0.,1.,sub+1)
    f=np.clip(offset[:,None,:]+t[:,:,None]*d,0.,1.)
    B=np.where(CORNERS,f[:,:,None,:],1.-f[:,:,None,:]).prod(axis=-1)
    mu,sd,ell=np.moveaxis(B@nodes,2,0)
    z=mu/np.maximum(sd,1.e-12)
    dt=h*width[:,None]/sub
    # Numerically integrate the local model on each small subsegment.
    # Use actual z endpoints to avoid a pole near a vacuum boundary.
    e=.5*(ell[:,:-1]+ell[:,1:])
    dz=z[:,:-1]-z[:,1:]
    mid=.5*(z[:,:-1]+z[:,1:])
    with np.errstate(divide="ignore",invalid="ignore"):
        integral=(log_ndtr(z[:,:-1])-log_ndtr(z[:,1:]))/dz
        mills=np.where(abs(dz)>1.e-5,integral,
                       np.exp(-.5*mid*mid-log_ndtr(mid))/math.sqrt(2.*math.pi))
    transmissions=[]
    for degree in (0,1):
        scaled=np.sqrt(dt*dt+.5*degree*np.diff(ell,axis=1)**2)/e
        u=dz/np.maximum(1.e-20,scaled)
        tau=mills*(dz*ndtr(u)+scaled*np.exp(-.5*u*u)/math.sqrt(2.*math.pi))
        transmissions.append(float(np.exp(-np.maximum(0.,tau).sum())))
        if profile and not degree:
            hazard=np.concatenate([np.zeros_like(tau[:,:1]),np.maximum(0.,tau)],axis=1)
            history=np.exp(-np.cumsum(hazard).reshape(t.shape))
    # Drop shared boundary duplicates. Keep coarse (even) points at
    # every boundary so both quadratures use the same GP realization.
    coarse=np.broadcast_to(np.arange(sub+1)%2==0,z.shape)
    keep=(z<7.)
    keep[1:,0]&=abs(start[1:]-start[:-1]-width[:-1])>1.e-8
    if profile:
        return t[keep]*h,ell[keep],z[keep],history[keep],entry
    # A negative start can also survive by staying negative. If a point
    # has z >= 7 this whole event has probability below Phi(-7).
    test_negative=all_active and float(z.max())<7.
    return t[keep]*h,ell[keep],z[keep],coarse[keep],transmissions,test_negative


def factor(t,ell,z,dim):
    """Columns of a pivoted Cholesky factor of the normalized nonstationary kernel."""
    n=len(t)
    basis=np.empty((n,min(64,n)))
    variance=np.ones(n)
    pivot=int(z.argmin())
    ell2=ell*ell
    for j in range(n):
        if j==basis.shape[1]:
            basis=np.pad(basis,((0,0),(0,min(j,n-j))))
        denom=ell2+ell2[pivot]
        row=(2.*ell*ell[pivot]/denom)**(.5*dim)*np.exp(-(t-t[pivot])**2/denom)
        if j:
            row-=basis[:,:j]@basis[pivot,:j]
        value=row/math.sqrt(variance[pivot])
        basis[:,j]=value
        variance-=value*value
        variance[pivot]=0.
        pivot=int(variance.argmax())
        if variance[pivot]<1.e-9:
            return basis[:,:j+1]
    return basis


def visibility(t,ell,z,coarse,samples,dim,rng):
    if not len(z):
        return 1.,1.,0
    if z[coarse].min(initial=10.) < -8.:
        return 0.,0.,0
    W=factor(t,ell,z,dim)
    rank=W.shape[1]
    w=np.maximum(W[:,0],1.e-100)
    sums=np.zeros(2)
    for begin in range(0,samples,128):
        B=rng.standard_normal((min(samples-begin,128),rank-1))@W[:,1:].T
        B+=z
        B/=w
        sums+=np.array([ndtr(B.min(axis=1)).sum(),ndtr(B[:,coarse].min(axis=1,initial=10.)).sum()])
    return sums[0]/samples,sums[1]/samples,rank


def probe(objects,dir_,args,rng,debug=False):
    result=np.ones(8)
    entry=1.e30
    rank=0
    for obj in objects:
        seg=pieces(obj,dir_)
        if seg is None:
            continue
        entry=min(entry,seg[-1])
        t,ell,z,coarse,loc,test_negative=along(seg,args.refine)
        if not len(t):
            continue
        a,b,n=visibility(t,ell,z,coarse,args.samples,1,rng)
        w=visibility(t,ell,z,coarse,args.samples,3,rng)[0] if args.compare3 else 1.
        positive=a
        if test_negative:
            x,y,_=visibility(t,ell,-z,coarse,args.samples,1,rng)
            a+=x
            b+=y
            if args.compare3:
                w+=visibility(t,ell,-z,coarse,args.samples,3,rng)[0]
        # Correct the local model for a possibly nonempty entrance.
        # The column with no negative-start term models a vacuum outside
        # the grid and an immediate collision if F(entry) is negative.
        result*=np.array([a,b,loc[0],loc[1],w,positive,ndtr(seg[-1])*loc[0],ndtr(seg[-1])])
        rank=max(rank,n)
        if debug:
            minima=find_peaks(-z,prominence=.25)[0]
            print("active",len(t),"min z",round(z.min(),3),"rank",n,"entry",round(entry,3),
                  "ell",ell.min(),ell.max(),"minima",
                  [(round(t[i],4),round(z[i],2),round(ell[i],4)) for i in minima if z[i]<3.][:10],
                  "T",result,flush=True)
    return result,entry,rank


def example(objects,patch):
    """Center of the upper-left pixel. Plot positive survival on the active band."""
    xy=np.array([[patch["x"]+.5,patch["y"]+.5]])
    _,d=camera(patch,xy)
    segments=[s for obj in objects if (s:=pieces(obj,d[0])) is not None]
    if len(segments)!=1:
        return None
    t,ell,z,local,entry=along(segments[0],1,profile=True)
    if not len(t):
        return None
    W=factor(t,ell,z,1)
    w=np.maximum(W[:,0],1.e-100)
    survival=np.zeros_like(t)
    rng=np.random.default_rng(8933371)
    count=16384
    for begin in range(0,count,128):
        r=rng.standard_normal((128,W.shape[1]-1))@W[:,1:].T
        r+=z
        r/=w
        np.minimum.accumulate(r,axis=1,out=r)
        survival+=ndtr(r).sum(axis=0)/count
    minima=find_peaks(-z,prominence=.25)[0]
    minima=minima[z[minima]<3.]
    x=np.linspace(t[0],t[-1],129)
    curves={k:np.interp(x,t,v).tolist() for k,v in [
        ("z",z),("ell",ell),("survival",survival),("local",ndtr(entry)*local)]}
    return dict(**curves,t=x.tolist(),x=patch["x"],y=patch["y"],samples=count,
                minima=[dict(t=t[i],z=z[i],ell=ell[i]) for i in minima])


def run(args):
    patch=select(args.scene,args.tile)
    print("Target",patch,flush=True)
    start=time.perf_counter()
    objects=read_objects(patch)
    print("Read in",time.perf_counter()-start,flush=True)
    xy=np.stack(np.meshgrid(np.arange(args.tile),np.arange(args.tile)),axis=-1).reshape(-1,2)
    xy=xy+[patch["x"]+.5,patch["y"]+.5]
    values=[]
    minimum=1.e30
    max_rank=0
    for rep in range(args.repeats):
        # Distinct Sobol dimensions per pixel avoid synchronizing every
        # other pixel's subpixel offset with the same geometric boundary.
        u=qmc.Sobol(2*len(xy),scramble=True,seed=45212+rep).random_base2(args.power).reshape(-1,2)
        jitter=np.where(u<.5,np.sqrt(2.*u)-1.,1.-np.sqrt(2.-2.*u))
        pos=xy if args.center else np.tile(xy,(2**args.power,1))+jitter
        eye,d=camera(patch,pos)
        rng=np.random.default_rng(761891+rep)
        rows=[]
        for i,ray in enumerate(d):
            data,entry,rank=probe(objects,ray,args,rng,args.center and i in (0,len(xy)//2+args.tile//2,len(xy)-1))
            minimum=min(entry,minimum)
            max_rank=max(max_rank,rank)
            rows.append(data)
        result=np.array(rows).mean(axis=0)
        print(rep,result.round(7),"min entrance",minimum,"rank",max_rank,"time",round(time.perf_counter()-start,2),flush=True)
        values.append(result)
        if args.center:
            return
    report=dict(**patch,repeats=args.repeats,subpixels=2**args.power,samples=args.samples,
                directions=len(d)*args.repeats,refine=args.refine,min_entry=minimum,rank=max_rank)
    for k,label in enumerate(("d1","coarse","local","corrected","d3","positive","entry_local","entry_positive")):
        if label=="d3" and not args.compare3:
            continue
        data=np.array(values)[:,k]
        report[label]=float(data.mean())
        report[label+"_se"]=float(data.std(ddof=1)/np.sqrt(len(data)))
    delta=np.array(values)[:,1]-np.array(values)[:,0]
    report.update(refinement=float(delta.mean()),refinement_se=float(delta.std(ddof=1)/np.sqrt(len(delta))))
    print(report,flush=True)
    if args.scene in ("DragonGPIS","ChessSet"):
        report["example"]=example(objects,patch)
    name=OUT/args.tag
    name.mkdir(exist_ok=True)
    (name/(args.scene+".json")).write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=MODELS,default="DragonGPIS")
    p.add_argument("--tile",type=int,choices=(8,16,32),default=8)
    p.add_argument("--power",type=int,default=1)
    p.add_argument("--repeats",type=int,default=16)
    p.add_argument("--refine",type=int,default=1)
    p.add_argument("--samples",type=int,default=256)
    p.add_argument("--center",action="store_true")
    p.add_argument("--compare3",action="store_true")
    p.add_argument("--tag",default="probes")
    args=p.parse_args()
    if min(args.samples,args.refine)<1 or args.power<0 or args.repeats<2:
        p.error("Expected positive sample counts and two or more repeats.")
    run(args)
