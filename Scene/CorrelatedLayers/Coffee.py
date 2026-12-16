"""Check the near-vacuum normalized mean and optical depth on CoffeeMug rays."""
import ctypes
import json
import math
import struct

import numpy as np
from scipy.special import ndtr, log_ndtr

from Fields import OUT, ROOT


def load():
    codec=ctypes.CDLL(str(ROOT/"build/windows-vs2022/bin/Release/blosc.dll"))
    decode=codec.blosc_decompress_ctx
    decode.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    decode.restype=ctypes.c_int
    grids=[]
    with (ROOT/"Scene/CoffeeMug/CoffeeMug.gpis").open("rb") as stream:
        header=struct.unpack("<IIf9I11fI",stream.read(96))
        assert header[:2]==(0x31535047,1)
        origin,h=header[12:15],header[15]
        for ch in range(3):
            nx,ny,nz=header[3+3*ch:6+3*ch]
            data=np.empty((nz,ny,nx), "<f2" if ch==0 else "<f4")
            for first in range(0,nz,8):
                slab=data[first:first+8]
                n,=struct.unpack("<I",stream.read(4))
                src=stream.read(n)
                if len(src)!=n or decode(src,slab.ctypes.data,slab.nbytes,4)!=slab.nbytes:
                    raise ValueError("Invalid slab")
            grids.append(data)
    return np.stack(grids,axis=-1),np.asarray(origin),h


def pieces(asset,x,y):
    g,origin,h=asset
    p=np.array([0.,1.1,3.3])
    w=np.array([.1,0.,-3.3])
    w/=np.linalg.norm(w)
    right=np.cross(w,[0.,1.,0.])
    fov=math.tan(math.pi/8.)
    d=w+right*(x+.5-192)*fov/192+np.array([0.,1.,0.])*(255.5-y)*fov/192
    d/=np.linalg.norm(d)
    p=(p-origin)/h
    with np.errstate(divide="ignore"):
        faces=(np.arange(g.shape[0])[:,None]-p)/d
    near,far=faces.min(axis=0).max(),faces.max(axis=0).min()
    t=np.unique(faces[(faces>=near)&(faces<=far)])
    assert len(t)>2
    cell=np.floor(p+(.5*(t[1:]+t[:-1]))[:,None]*d).astype(int)
    corners=((np.arange(8)[:,None] >> np.arange(3))&1)
    xx,yy,zz=np.moveaxis(cell[:,None,:]+corners,2,0)
    nodes=g[zz,yy,xx].astype(float)
    return t,nodes,corners,p-cell,d,h


def integrate(segments,subdivisions,bounded=False):
    t,nodes,corners,p,d,h=segments
    dt=np.diff(t)[:,None]/subdivisions
    f=p[:,None,:]+(t[:-1,None]+dt*(np.arange(subdivisions)+.5))[:,:,None]*d
    values=np.where(corners,f[:,:,None,:],1.-f[:,:,None,:])
    slope=(2.*corners-1.)*d
    B=values.prod(axis=-1)
    deriv=sum(slope[:,k]*values[:,:,:,(k+1)%3]*values[:,:,:,(k+2)%3] for k in range(3))
    mu,sd,ell=np.moveaxis(B@nodes,2,0)
    dmu,dsd,_=np.moveaxis(deriv@nodes,2,0)
    z=mu/np.maximum(sd,1.e-12)
    rate=(z*dsd-dmu)/np.maximum(sd,1.e-12)
    u=rate*ell/h
    dz=rate*dt
    area=u*ndtr(u)+np.exp(-.5*u*u)/math.sqrt(2.*math.pi)
    slope=u
    if bounded:
        lo=nodes[:,:,0].min(axis=1)[:,None]
        hi=np.maximum(nodes[:,:,1].max(axis=1)[:,None],1.e-12)
        floor=lo/hi
        limit=2.*np.maximum(0.,z-floor)
        dz=np.where((lo>0.) & (np.ptp(nodes[:,:,1],axis=1)[:,None]>0.),
                    np.clip(dz,-limit,limit),dz)
        slope=dz*ell/(dt*h)
    with np.errstate(invalid="ignore",divide="ignore"):
        tau=np.where(abs(dz)>.02,area/slope*(log_ndtr(z+.5*dz)-log_ndtr(z-.5*dz)),
                     dt*h/ell*area*np.exp(-.5*z*z-log_ndtr(z))/math.sqrt(2.*math.pi))
    tau=np.where((u>=-5)&(z-.5*abs(dz)<=6),tau,0.)
    if bounded:
        tau=np.where(floor<=6.,tau,0.)
    return tau.sum(axis=1),z.min(axis=1),(z-.5*abs(dz)).min(axis=1)


def diagnose(asset,x,y):
    seg=pieces(asset,x,y)
    t,nodes,corners,p,d,h=seg
    tau,z,low=integrate(seg,1)
    ref,zref,lo=integrate(seg,64,True)
    bounded=integrate(seg,1,True)[0]
    keep=nodes[:,:,0].min(axis=1)<=6.*np.maximum(1.e-12,nodes[:,:,1].max(axis=1))
    worst=int(np.argmax(tau-ref*keep))
    std=nodes[worst,:,1]
    ratios=nodes[worst,:,0]/np.maximum(std,1.e-12)
    return dict(x=x,y=y,z_mid=float(z[worst]),linear_min=float(low[worst]),fine_min=float(zref[worst]),
                node_min=float(ratios.min()),sd_min=float(std.min()),sd_max=float(std.max()),
                mu_min=float(nodes[worst,:,0].min()),mu_max=float(nodes[worst,:,0].max()),
                max_tau=float(tau[worst]),T=float(np.exp(-tau.sum())),T64=float(np.exp(-ref[keep].sum())),
                T1=float(np.exp(-tau[keep].sum())),Tbounded=float(np.exp(-bounded.sum())),
                T16=float(np.exp(-integrate(seg,16,True)[0].sum())))


if __name__=="__main__":
    asset=load()
    report=[]
    for x,y in ((167,139),(169,133),(168,140),(168,133),(166,139),(200,158),(202,195),(190,241),
                (167,136),(238,297),(217,298)):
        row=diagnose(asset,x,y)
        report.append(row)
        print(x,y,"z mid/proposed/fine/node",*[round(row[k],5) for k in ("z_mid","linear_min","fine_min","node_min")],
              "sigma",row["sd_min"],row["sd_max"],"T",*[round(row[k],6) for k in ("T","T1","Tbounded","T16","T64")],flush=True)
    (OUT/"coffee-diagnostic.json").write_text(json.dumps(report,indent=2,allow_nan=False))
