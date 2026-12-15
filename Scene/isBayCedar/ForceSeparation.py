"""Force separate directional GP components, then project their mean gradient contrast.

Inputs are training-only unsigned normal clusters. Distances in the sparse
projection are in grid units. Output means are in world units, and packed Q
is in inverse squared voxel widths as required by CedarField.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy import sparse

from InitMixture import EYE, ROOT, UNPACK, projector

WORK = ROOT/'separation-196'
SHARED = ROOT/'mixture-196/shared/fitted'
BASE = ROOT/'visibility-fit-196/base'
LOW, HIGH = 2.**-2, .32**-2


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))


def pack(matrix):
    return matrix[..., [0,1,2,0,0,1],[0,1,2,1,2,2]]


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-14)


def separate(axes,angle):
    """Rotate a pair symmetrically about its acute bisector, preserving orientation signs."""
    a,b = axes[:,0],axes[:,1]
    sign = np.where((a*b).sum(1,keepdims=True)<0.,-1.,1.)
    other = sign*b
    bisector = unit(a+other)
    tangent = unit(a-other)
    degenerate = np.linalg.norm(a-other,axis=1) < 1.e-7
    if degenerate.any():
        v = a[degenerate]
        smallest = np.eye(3)[np.argmin(np.abs(v),axis=1)]
        tangent[degenerate] = unit(np.cross(v,smallest))
    half = .5*np.maximum(np.arccos((a*other).sum(1).clip(0.,1.)),np.deg2rad(angle))
    c,s = np.cos(half[:,None])*bisector,np.sin(half[:,None])*tangent
    result = np.stack((unit(c+s),sign*unit(c-s)),axis=1)
    assert np.abs((result[:,0]*result[:,1]).sum(1)).max() <= np.cos(np.deg2rad(angle))+1.e-6
    return result


def precision(mode,moment,axes,sigma):
    # Assume unit leaf gradients with both signs equally likely. This gives
    # M = E[n n^T] as a proxy for the gradient covariance, even for open leaves.
    if mode=='moment':
        eig,v = np.linalg.eigh(moment[...,UNPACK])
        q = (eig/sigma[:,None,None]**2).clip(LOW,HIGH)
        return pack((v*q[...,None,:]) @ v.swapaxes(-2,-1))
    return LOW*EYE+(HIGH-LOW)*projector(axes)


def output(work,key,source,meta,config,delta=None):
    root = work/key
    dst = root/'fitted'
    dst.mkdir(parents=True,exist_ok=True)
    for file in ('sigma.f32','precision.f32','precision2.f32'):
        if (source/file).resolve()!=(dst/file).resolve():
            copyfile(source/file,dst/file)
    if delta is not None:
        mean = np.fromfile(source/'mean.f32',dtype='<f4')
        for name,sgn in (('mean',1),('mean2',-1)):
            (mean+sgn*delta).astype('<f4').tofile(dst/(name+'.f32'))
    elif source!=dst:
        copyfile(source/'mean.f32',dst/'mean.f32')
    write(dst/'mixture.json',meta)
    write(root/'fit.json',dict(config=dict(max_ell=2.,mixture=meta['mode'],name=key,**config)))
    print('Exported',root,flush=True)


def bake(work,stage,angle):
    info = read(BASE/'field.json')
    shape = tuple(info['shape'])
    h = info['voxel_size']
    active = np.fromfile(BASE/'sigma.f32',dtype='<f4')>.1*h
    sigma = np.fromfile(SHARED/'sigma.f32',dtype='<f4')[active].astype(float)/h
    base_meta = read(SHARED/'mixture.json')
    if base_meta['mode']!='shared' or base_meta['probability_first']!=.5:
        raise ValueError('Expected a shared equal-weight starting field')
    with np.load(work/'targets.npz') as f:
        observed = (f['weight']>1.e-6).all(1)
        raw = unit(f['axes'][observed].astype(float))
        axes = separate(raw,angle)
        moment = f['moments'][observed].astype(float)
        if not np.allclose(moment[:,:,:3].sum(2),1.,atol=1.e-5):
            raise ValueError('Invalid normalized moments')
    chosen = np.flatnonzero(active)[observed]
    base = dict(nodes=int(active.sum()),observed=len(chosen),angle_min=angle,
                rotated=int((np.abs((raw[:,0]*raw[:,1]).sum(1))>np.cos(np.deg2rad(angle))).sum()))
    print('Node selection',base,flush=True)
    if stage in ('all','kernels'):
        for name in ('moment','axes'):
            q = precision(name,moment,axes,sigma[observed])
            fit = work/name/'fitted'
            fit.mkdir(parents=True,exist_ok=True)
            for j,file in enumerate(('precision.f32','precision2.f32')):
                a = np.fromfile(SHARED/file,dtype='<f4').reshape(-1,6)
                a[chosen] = q[:,j,:]
                a.tofile(fit/file)
            for file in ('mean.f32','sigma.f32'):
                copyfile(SHARED/file,fit/file)
            err = (q*sigma[observed,None,None]**2-moment)[...,UNPACK]
            config = dict(base,epochs=0,covariance_rmse=float(np.sqrt((err**2).sum((-1,-2)).mean())))
            output(work,name,fit,base_meta,config)
    if stage in ('all','means'):
        with np.load(work/'targets.npz') as f:
            xyz = f['xyz']
        d,stats = project(shape,chosen,axes,xyz,sigma[observed])
        delta = np.zeros(active.size,dtype='<f4')
        delta[chosen] = d*h
        output(work,'split',work/'axes/fitted',dict(base_meta,mode='means'),
               dict(base,epochs=0,gradient_projection=stats),delta)

def system(shape,index,axes,xyz):
    """Weighted trilinear gradient least squares in units of one voxel."""
    lookup = np.full(np.prod(shape),-1,np.int32)
    lookup[index] = np.arange(len(index))
    stride = np.array([1,shape[2],shape[1]*shape[2]],np.int32)
    offsets = np.array(list(np.ndindex(2,2,2)),np.int32)
    offsets1d = offsets@stride
    K = sparse.csr_matrix((len(index),len(index)),dtype=np.float64)
    rhs = np.zeros(len(index))
    initial = total = 0.
    for start in range(0,len(xyz),65536):
        points = xyz[start:start+65536].astype(float)
        cell = np.floor(points).astype(np.int32)
        if np.any(cell<0) or np.any(cell+1>=np.array(shape[::-1])):
            raise ValueError('Hit outside the interpolation domain')
        local = points-cell
        idx = lookup[(cell@stride)[:,None]+offsets1d]
        ok = idx>=0
        idx = idx.clip(min=0)
        w = np.where(offsets,local[:,None],1.-local[:,None])
        support = w.prod(2)*ok
        mass = support.sum(1)
        # The signs of a_k have been aligned before spatial interpolation.
        target = unit(np.einsum('ij,ijkl->ikl',support,axes[idx]))
        target = .5*(target[:,0]-target[:,1])
        scale = np.sqrt(mass)
        deriv = (w[..., [1,2,0]]*w[..., [2,0,1]]*(2*offsets-1))
        deriv *= (ok*scale[:,None])[:,:,None]
        ind = np.broadcast_to(idx[:,None],(len(idx),3,8)).copy().ravel()
        G = sparse.csr_matrix((deriv.transpose(0,2,1).copy().ravel(),ind,
                              np.arange(0,len(ind)+1,8,dtype=np.int32)),shape=(len(idx)*3,len(index)))
        G.eliminate_zeros()
        y = (target*scale[:,None]).ravel()
        K = K + G.T @ G
        rhs += G.T@y
        initial += y@y
        total += mass.sum()
    return K,rhs,initial,total


def project(shape,index,axes,xyz,cap):
    # Minimize ||G delta - (a1-a2)/2||^2 + a diagonal ridge under
    # |delta_i| <= sigma_i. Unsupported nodes retain the baseline mean.
    K,rhs,start,weight = system(shape,index,axes,xyz)
    if not start>0 or not weight>0:
        raise ValueError('No supported gradient targets')
    ridge = .1*K.diagonal()+.01
    step = 1./(np.asarray(abs(K).sum(1)).ravel()+ridge)
    d = np.zeros(len(index))
    for i in range(160):
        next_d = np.clip(d+step*(rhs-K@d-ridge*d),-cap,cap)
        change = np.max(np.abs(next_d-d))
        d = next_d
        if change < 1.e-7:
            break
    error = start-2*(d@rhs)+d@(K@d)
    if not 0<=error<start:
        raise ValueError('Failed to improve the gradient projection')
    stats = dict(sweeps=i+1,last_step=float(change),before=float(np.sqrt(start/weight)),
                 after=float(np.sqrt(error/weight)),saturated=float(np.mean(np.abs(d)>=cap)),
                 node_separation_p50=float(np.median(2*np.abs(d)/cap)))
    print('Half gradient difference',stats,flush=True)
    return d,stats


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--stage',choices=['all','kernels','means'],default='all')
    p.add_argument('--angle',type=float,default=60.)
    args = p.parse_args()
    if not 0<args.angle<=90:
        p.error('Minimum unsigned angle must be in (0,90] degrees')
    bake(args.work,args.stage,args.angle)
