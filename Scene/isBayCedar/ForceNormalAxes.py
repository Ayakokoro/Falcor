"""Stress test Bay Cedar with maximum anisotropy aligned to observed mesh normals.

This uses the original visibility field, no camera frames or test chords. Each
observed canopy node gets the principal axis of the local second moment n n^T.
"""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]/'build/isBayCedar'


def clamp_conditional(args):
    """A paired intervention on the fitted field. Change only eigenvalues."""
    source = args.work/'wide_cond'
    out = args.work/'clamped'
    log = json.loads((source/'fit.json').read_text())
    (out/'fitted').mkdir(parents=True,exist_ok=True)
    for name in ('mean.f32','sigma.f32'):
        copyfile(source/'fitted'/name,out/'fitted'/name)
    packed = np.fromfile(source/'fitted/precision.f32',dtype='<f4').reshape(-1,6)
    h = json.loads((args.base/'base/field.json').read_text())['voxel_size']
    mask = np.fromfile(args.base/'base/sigma.f32',dtype='<f4')>.1*h
    q = packed[mask].astype(np.float64)
    eig,axes = np.linalg.eigh(q[:,[[0,3,4],[3,1,5],[4,5,2]]])
    new = (axes*eig.clip(min=.55**-2)[:,None,:]) @ axes.transpose(0,2,1)
    packed[mask] = new[:,[0,1,2,0,0,1],[0,1,2,1,2,2]]
    packed.tofile(out/'fitted/precision.f32')
    log['config'].update(name='clamped',max_ell=.55,source='wide_cond',postprocess=True)
    log.pop('stats',None)
    (out/'fit.json').write_text(json.dumps(log,indent=2,allow_nan=False))
    print('Capped',int((eig[:,0]<.55**-2).sum()),'of',len(eig),'canopy nodes')


def bake(args):
    base = args.base/'base'
    info = json.loads((base/'field.json').read_text())
    shape = tuple(info['shape'])
    h = info['voxel_size']
    def grid(path):
        return np.memmap(path,dtype='<f4',mode='r',shape=shape)
    sd = grid(base/'sigma.f32')
    mask = sd > .1*h
    wood = ((sd>0) & ~mask).astype(np.float32)
    index = np.full(shape,-1,np.int32)
    index[mask] = np.arange(mask.sum())
    initial = args.base/'full/fitted'
    m,s = [grid(initial/k) for k in ('mean.f32','sigma.f32')]
    rays = np.memmap(args.data/'chords32.f32',dtype='<f4',mode='r').reshape(-1,8)
    hits = np.memmap(args.data/'normals32.f32',dtype='<f4',mode='r').reshape(len(rays),4)
    if len(rays)!=32*mask.sum():
        raise ValueError('Expected 32 rays per canopy node')
    # XYZ positions, ZYX storage. As in FitJointNormal, omit the first ray
    # per node and any chord touching wood at the 101 visibility queries.
    moment = np.zeros((mask.sum(),6))
    count = 0
    t = np.linspace(-4.,4.,101,dtype=np.float32)
    for start in range(0,len(rays),65536):
        ids = np.arange(start,min(start+65536,len(rays)))
        ids = ids[(ids%32!=0)&(rays[ids,6:8].sum(1)>0)]
        def sample(a,xyz):
            return map_coordinates(a,np.moveaxis(xyz[...,::-1],-1,0),order=1,mode='nearest')
        p,d = rays[ids,:3],rays[ids,3:6]
        origin = p-4*d
        ids = ids[sample(m,origin)>5*sample(s,origin)]
        p,d = rays[ids,:3],rays[ids,3:6]
        valid = sample(wood,p[:,None,:]+d[:,None,:]*t[None,:,None]).max(axis=1)==0
        ids = ids[valid]
        n = hits[ids,:3]
        count += len(n)
        xyz = rays[ids,:3]+hits[ids,3:4]*rays[ids,3:6]
        f = np.floor(xyz).astype(np.int32)
        u = xyz-f
        products = n[:,[0,1,2,0,0,1]]*n[:,[0,1,2,1,2,2]]
        for off in np.ndindex(2,2,2):
            x,y,z = (f+off).T
            node = index[z,y,x]
            use = node>=0
            weights = np.prod(np.where(off,u,1-u),axis=1)
            np.add.at(moment,node[use],weights[use,None]*products[use])

    observed = moment[:,:3].sum(1)>1.e-6
    eig, V = np.linalg.eigh(moment[observed][:,[[0,3,4],[3,1,5],[4,5,2]]])
    v = V[:,:,2]
    projector = v[:,[0,1,2,0,0,1]]*v[:,[0,1,2,1,2,2]]
    high,low = .32**-2,2.**-2
    # Preserve the prior kernel where there is no directional observation.
    ell = grid(base/'ell.f32')
    precision = np.zeros((*shape,6),dtype='<f4')
    precision[...,:3] = np.square(h/ell)[...,None]
    rows = precision[mask]
    rows[observed] = low*np.array([1.,1.,1.,0.,0.,0.])+(high-low)*projector
    precision[mask] = rows
    out = args.work/'forced'
    (out/'fitted').mkdir(parents=True,exist_ok=True)
    for name in ('mean.f32','sigma.f32'):
        copyfile(initial/name,out/'fitted'/name)
    precision.tofile(out/'fitted/precision.f32')
    log = dict(config=dict(epochs=0,lr=0.,regularization=0.,max_ell=2.,weight=0.,visibility_weight=0.),
               mesh_hits=count,observed_nodes=int(observed.sum()),nodes=int(mask.sum()),
               median_principal_fraction=float(np.median(eig[:,2]/eig.sum(1))))
    print(log,flush=True)
    (out/'fit.json').write_text(json.dumps(log,indent=2,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=ROOT/'normal-limit-196')
    p.add_argument('--base',type=Path,default=ROOT/'visibility-fit-196')
    p.add_argument('--data',type=Path,default=ROOT/'joint-normal-196')
    p.add_argument('--clamp-conditional',action='store_true',help='Cap the fitted wide_cond tensor at 0.55h instead')
    args = p.parse_args()
    if args.clamp_conditional:
        clamp_conditional(args)
    else:
        bake(args)
