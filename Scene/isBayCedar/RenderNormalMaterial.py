"""Isolate Bay Cedar first-hit color / normal response and run mesh PT material controls.

Run with Falcor's Release Python bindings. Neither the mesh nor the VDB is modified.
"""
import argparse
import json
from pathlib import Path

import falcor as f
import numpy as np

from RenderGPIS import CAMERA, cedar_graph
from RenderPT import HERE, OUTPUT
from RenderVisibilityLOD import SEED, asset, configure, jitter, mesh_graph, tent


OUT = OUTPUT / 'normal-material'
VIEWS = [(196, 'detail', 2048), (385, 'detail', 512), (385, 'whole', 256)]
SUN = np.array([-.69,.68,.25], dtype=np.float32)
SUN /= np.linalg.norm(SUN)
LEAF = np.array([.116,.275,.035],dtype=np.float32)
WOOD = np.array([.21,.106,.048],dtype=np.float32)
TRANSMISSION = .22
TRANS_COLOR = np.array([.22,.39,.052],dtype=np.float32)


def read(graph, name, h, w):
    return graph.get_output(name).to_numpy().reshape(h,w,4)


def features(hit, normal, albedo, leaf=None):
    # All channels are unconditional first moments. Divide by coverage *after* filtering.
    d = (normal*SUN).sum(-1,keepdims=True)
    cosine = np.maximum(d,0.)
    hemi = np.maximum(-d,0.)
    correction = np.zeros_like(albedo)
    if leaf is not None:
        correction = leaf[...,None]*TRANSMISSION*(TRANS_COLOR*hemi-LEAF*cosine)
    f = np.concatenate((np.ones_like(d),albedo,cosine,albedo*cosine,
                        normal,correction,hemi),axis=-1)
    return np.where(hit[...,None],f,0.)


def mesh(app, info, key, n, stage, out):
    graph = mesh_graph(app, key+'-'+stage)
    guides = stage=='original'
    if guides:
        graph.mark_output('Mesh.guideNormalW')
        graph.mark_output('Mesh.diffuseOpacity')
    h,w = info['height']+2,info['width']+2
    app.frame()  # The new generator starts on the next frame after a resize.
    rgb = np.zeros((h-2,w-2,3),np.float64)
    sums = np.zeros((h-2,w-2,15),np.float64)
    shifts=[]
    for i in range(n):
        app.frame()
        pos = read(graph,'Mesh.posW',h,w)
        dx,dy = jitter(pos,info)
        shifts.append((dx,dy))
        rgb += tent(read(graph,'PT.color',h,w)[...,:3],dx,dy)
        hit = pos[...,1]>1.e-4
        if guides:
            normal = read(graph,'Mesh.guideNormalW',h,w)[...,:3]
            refl = read(graph,'Mesh.diffuseOpacity',h,w)[...,:3]
            # GBufferRT writes (1-transmission)*baseColor, not the original base color.
            leaf = refl[...,1]>.15
            albedo = np.where(leaf[...,None],LEAF,WOOD)
            if i==0:
                expected = albedo*(1.-TRANSMISSION*leaf[...,None])
                if not np.allclose(refl[hit],expected[hit],atol=.001):
                    raise RuntimeError(f'Unexpected mesh reflection {refl[hit][:3]}')
                if not np.allclose((normal[hit]**2).sum(-1),1.,atol=.003):
                    raise RuntimeError('Invalid shading normals')
            vals = features(hit,normal,albedo,leaf)
        else:
            vals = np.broadcast_to(hit[...,None],(h,w,1))
        sums[...,:vals.shape[-1]] += tent(vals,dx,dy)
        if i==0 or (i+1)%512==0:
            print(key,stage,i+1,'mean',rgb.mean((0,1))/(i+1),flush=True)
    if not (np.isfinite(rgb).all() and np.isfinite(sums).all()):
        raise ValueError('Non-finite mesh outputs')
    np.savez(out/f'{key}-{stage}.npz',features=sums/n, rgb=rgb/n, shifts=shifts, spp=n)


def gpis(app, info, key, level, n, out):
    # Primary albedo and normalDepth here come from one and the same flight.
    graph = cedar_graph(app.create_render_graph('CedarGuides-'+key),asset(level,'fitted'),primary=True)
    graph.mark_output('GPIS.normalDepth')
    graph.mark_output('GPIS.color')
    app.render_graph = graph
    h,w = info['height'],info['width']
    graph.get_pass('GPIS').set_properties(dict(seed=SEED+98765 if n==2048 else SEED))
    sums = np.zeros((h,w,15),np.float64)
    for i in range(n):
        app.frame()
        rgba = read(graph,'GPIS.color',h,w)
        guide = read(graph,'GPIS.normalDepth',h,w)
        hit = rgba[...,3]>0.
        if not np.array_equal(hit,guide[...,3]>=0.):
            raise ValueError('GPIS primary guide and albedo masks differ')
        if i==0 and not np.allclose((guide[...,:3][hit]**2).sum(-1),1.,atol=.003):
            raise ValueError('Invalid GPIS normal')
        sums += features(hit,guide[...,:3],rgba[...,:3])
        if i==0 or (i+1)%512==0:
            print(key,'GPIS',i+1,'coverage',sums[...,0].mean()/(i+1),flush=True)
    if not np.isfinite(sums).all():
        raise ValueError('Non-finite GPIS outputs')
    np.savez(out/f'{key}-gpis.npz',features=sums/n,spp=n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['mesh','gpis'])
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--detail-only',action='store_true')
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    is_mesh = args.mode=='mesh'
    model=json.loads((HERE/'geometry/model.json').read_text())
    app=f.Testbed(width=640,height=400,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    if is_mesh:
        app.load_scene(HERE/'isBayCedar.pyscene',build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
        if app.scene.stats['instancedTriangleCount']!=model['triangles']+2:
            raise RuntimeError('Unexpected triangle count')
        materials={m.name:m for m in app.scene.materials}
        print('mesh materials',list(materials),flush=True)
        leaves=materials['Bay cedar foliage']
        bark=materials['Bay cedar bark']
        print('material settings',leaves.diffuseTransmission,leaves.indexOfRefraction,bark.indexOfRefraction,flush=True)
        if abs(leaves.diffuseTransmission-TRANSMISSION)>.001:
            raise RuntimeError('Unexpected leaf transmission')
    else:
        app.load_scene(CAMERA)
    stages = ['original','opaque','zeroF0'] if is_mesh else ['gpis']
    for stage in stages:
        if stage=='opaque':
            leaves.diffuseTransmission=0.
        if stage=='zeroF0':
            leaves.indexOfRefraction=1.
            bark.indexOfRefraction=1.
        for level,view,spp in VIEWS:
            if args.detail_only and view!='detail':
                continue
            info=configure(app,model,level,view,int(is_mesh))
            key=f'{level}-{view}'
            if is_mesh:
                mesh(app,info,key,spp,stage,out)
            else:
                gpis(app,info,key,level,spp,out)


if __name__=='__main__':
    main()
