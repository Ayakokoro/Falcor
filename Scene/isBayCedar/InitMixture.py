"""Initialize two coherent unsigned normal clusters from training chords only.

The output is indexed by the C-order active ZYX nodes of the original grid.
Each normalized 0.32^2 Q is packed as xx yy zz xy xz yz in voxel coordinates.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter

ROOT = Path(__file__).resolve().parents[2]/'build/isBayCedar'
UNPACK = [[0,3,4],[3,1,5],[4,5,2]]
EYE = np.array([1.,1.,1.,0.,0.,0.],dtype=np.float32)


def projector(n):
    return n[..., [0,1,2,0,0,1]]*n[..., [0,1,2,1,2,2]]


def principal(m):
    return np.linalg.eigh(m[...,UNPACK])[1][...,2]


def training_hits(base,data):
    info = json.loads((base/'base/field.json').read_text())
    shape = tuple(info['shape'])
    def grid(name):
        return np.memmap(base/name,mode='r',dtype='<f4',shape=shape)
    sd = grid('base/sigma.f32')
    mask = sd>.1*info['voxel_size']
    wood = ((sd>0)&~mask).astype(np.float32)
    # Only centers within five nodes of wood can include a nonzero trilinear
    # wood weight on a chord of radius 4. Test these at all 101 positions.
    near = maximum_filter(wood,size=11)
    m,s = [grid('full/fitted/'+k+'.f32') for k in ('mean','sigma')]
    rays = np.memmap(data/'chords32.f32',mode='r',dtype='<f4').reshape(-1,8)
    hits = np.memmap(data/'normals32.f32',mode='r',dtype='<f4').reshape(len(rays),4)
    if len(rays)!=32*mask.sum():
        raise ValueError('Unexpected training chord count')
    t = np.linspace(-4.,4.,101,dtype=np.float32)
    def sample(a,p):
        return map_coordinates(a,np.moveaxis(p[...,::-1],-1,0),order=1,mode='nearest')
    chosen = []
    for start in range(0,len(rays),65536):
        ids = np.arange(start,min(start+65536,len(rays)))
        ids = ids[(ids%32!=0)&(rays[ids,6:8].sum(1)>0)]
        origin = rays[ids,:3]-4*rays[ids,3:6]
        ids = ids[sample(m,origin)>5*sample(s,origin)]
        test = near[tuple(np.rint(rays[ids,:3]).astype(int).T[::-1])]>0
        p,d = rays[ids[test],:3],rays[ids[test],3:6]
        test[test] = sample(wood,p[:,None]+d[:,None]*t[None,:,None]).max(axis=1)>0
        chosen.append(ids[~test])
    ids = np.concatenate(chosen)
    if not len(ids) or (ids%32==0).any():
        raise ValueError('Invalid train/holdout split')
    return mask,rays[ids,:3]+hits[ids,3:4]*rays[ids,3:6],hits[ids,:3]


def global_axes(normals):
    # Unsigned angle clustering, minimizing sin²(angle) = 1 - (n·a)².
    n = normals[::8].astype(float)
    _,v = np.linalg.eigh(n.T@n)
    axes = v[:,::-1].T[:2]
    for _ in range(10):
        right = np.abs(n@axes[1])>np.abs(n@axes[0])
        axes = np.array([np.linalg.eigh(c.T@c)[1][:,-1] for c in (n[~right],n[right])])
    return axes.astype(np.float32)


def splats(mask,xyz):
    lookup = np.full(mask.shape,-1,np.int32)
    lookup[mask] = np.arange(mask.sum())
    f = np.floor(xyz).astype(np.int32)
    u = xyz-f
    chunks = []
    for off in np.ndindex(2,2,2):
        x,y,z = (f+off).T
        idx = lookup[z,y,x]
        ids = np.flatnonzero(idx>=0).astype(np.int32)
        weights = np.prod(np.where(off,u[ids],1-u[ids]),axis=1)
        chunks.append((idx[ids],ids,weights.astype(np.float32)))
    return lookup, chunks


def align(axes,lookup):
    # D_i = a0 a0^T - a1 a1^T. Swapping two labels negates D_i.
    # On the bipartite voxel graph, choose each swap to increase the sum
    # of tr(D_i D_j) across adjacent nodes, retaining a small global anchor.
    ij = []
    for axis in range(3):
        v = np.moveaxis(lookup,axis,0)
        i,j = v[:-1],v[1:]
        keep = (i>=0)&(j>=0)
        ij.append((i[keep],j[keep]))
    i,j = (np.concatenate(col) for col in zip(*ij))
    proj = projector(axes)
    diff = proj[:,0]-proj[:,1]
    diff[:,3:] *= np.sqrt(2.)
    weights = (diff[i]*diff[j]).sum(1)
    sign = np.ones(len(axes),np.float32)
    parity = sum(np.nonzero(lookup>=0))%2
    for _ in range(6):
        for side in (0,1):
            vote = (np.bincount(i,weights*sign[j],minlength=len(axes))
                    +np.bincount(j,weights*sign[i],minlength=len(axes)))
            k = parity==side
            sign[k] = np.where(vote[k]<-.02,-1.,1.)
    before,after = weights.sum(),(weights*sign[i]*sign[j]).sum()
    print(f'Neighbor alignment {before:.2f} -> {after:.2f}, swaps={int((sign<0).sum())}',flush=True)
    axes[sign<0] = axes[sign<0,::-1]


def initialize(base,data):
    mask,xyz,n = training_hits(base,data)
    count = int(mask.sum())
    seeds = global_axes(n)
    print(f'{len(n)} mesh hits, {count} active nodes, seeds={seeds}',flush=True)
    lookup,chunks = splats(mask,xyz)
    axes = np.broadcast_to(seeds,(count,2,3)).copy()
    products = projector(n)
    for step in range(3):
        # A weak pseudocount retains distinct, globally consistent axes for
        # unobserved nodes and empty clusters without using any test data.
        m = np.zeros((count*2,6),np.float32)
        for idx,ids,w in chunks:
            score = (axes[idx]*n[ids,None]).sum(2)**2
            group = 2*idx+(score[:,1]>score[:,0])
            np.add.at(m,group,products[ids]*w[:,None])
        m = m.reshape(count,2,6)
        axes = principal(m+.06*projector(seeds))
        print(f'Angular iteration {step+1}',flush=True)
    support = m[...,:3].sum(2)>1.e-6
    print(f'Observed nodes {support.any(1).sum()}, both groups {support.all(1).sum()}',flush=True)
    align(axes,lookup)
    # Weak anisotropy. Retain room for gradient updates in both directions.
    return (.76*EYE + .22*projector(axes)).astype('<f4')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'visibility-fit-196')
    p.add_argument('--data',type=Path,default=ROOT/'joint-normal-196')
    p.add_argument('--out',type=Path,default=ROOT/'mixture-196/init')
    args = p.parse_args()
    result = initialize(args.base,args.data)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite tensor')
    args.out.mkdir(parents=True,exist_ok=True)
    np.save(args.out/'initial.npy',result)
    print(args.out/'initial.npy',result.shape,result.dtype,flush=True)


if __name__=='__main__':
    main()
