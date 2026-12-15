"""Render paired Bay Cedar free-flight and shading controls in the same Falcor pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from RunMixture import BASE, HERE, RELEASE, ROOT


OUT = BASE/'four-way-196'
ASSET = BASE/'mixture-196/shared.vdb'
VIS_ONLY = BASE/'visibility-fit-196/cedar-fit-196.vdb'
AXES = BASE/'transverse-196/axes.bin'
REF = BASE/'visibility-lod'


def pack(work):
    base = BASE/'visibility-fit-196/base'
    info = json.loads((base/'field.json').read_text())
    sigma = np.fromfile(base/'sigma.f32', '<f4')/info['voxel_size']
    fixed = np.fromfile(BASE/'mixture-196/shared/fitted/sigma.f32', '<f4')/info['voxel_size']
    active = sigma > .1
    wood = (sigma > 0) & ~active
    if not (np.array_equal(wood,(fixed>0) & (fixed<.05)) and
            np.array_equal(active,fixed>.05) and np.prod(info['shape']) == len(fixed)):
        raise ValueError('Active, wood and background masks do not match the GP asset')
    ids = np.zeros_like(sigma, dtype='<u4')
    ids[wood] = 0xffffffff
    ids[active] = np.arange(1,1+active.sum())
    for key,channels in [('A',1),('B',7)]:
        buf = np.zeros((active.sum()+1,channels),'<f4')
        buf[1:,0] = np.fromfile(work/'local'/(key+'.f32'),'<f4')[active]
        if key=='B':
            buf[0,:] = [6.,*[1./.32**2]*3,0.,0.,0.]
            buf[1:,1:] = np.fromfile(work/'local/Bq.f32','<f4').reshape(len(ids),6)[active]
        elif buf.min()<0:
            raise ValueError('Negative volume rate')
        if not np.isfinite(buf).all():
            raise ValueError('Invalid rate')
        with (work/'local'/(key+'.bin')).open('wb') as f:
            f.write(struct.pack('<8s5I',b'CEDARLC1',*info['shape'][::-1],channels,active.sum()))
            ids.tofile(f)
            buf.tofile(f)
    print('Pack',active.sum(),'canopy nodes and',wood.sum(),'wood nodes',flush=True)


def profile(app, frames):
    p = app.profiler
    p.enabled, p.paused = True, False
    try:
        for _ in range(8):
            app.frame()
        p.start_capture(frames+1)
        for _ in range(frames+1):
            app.frame()
        events = p.end_capture()['events']
    finally:
        p.enabled = False
    times = next(v['records'] for k,v in events.items() if k.endswith('/GPIS/gpu_time'))
    if len(times)!=frames or min(times)<=0 or not np.isfinite(times).all():
        raise ValueError(f'Invalid GPU times {times}')
    return dict(frames_ms=list(map(float,times)),median_ms=float(np.median(times)))


def capture(work, key, view, smoke):
    import falcor as f
    from RenderGPIS import CAMERA, cedar_graph
    from RenderVisibilityLOD import SEED, configure
    from RenderNormalMaterial import features, read
    seed = SEED + (98765 if view=='detail' else 0)
    out = work/('smoke' if smoke else 'renders')/view/key
    out.mkdir(parents=True,exist_ok=True)
    options = dict(seed=seed)
    if key not in ('D','D0'):
        options.update(sdfTransverseMode=7,sdfTransverseFile=str(AXES.resolve(strict=True)))
    if key in ('A','B'):
        options['sdfLocalRateFile'] = str((work/'local'/(key+'.bin')).resolve(strict=True))
    app = f.Testbed(width=640,height=400,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(CAMERA)
    scene = json.loads((HERE/'geometry/model.json').read_text(encoding='utf-8'))
    info = configure(app,scene,196,view,0)
    ref = REF/'check' if view=='detail' else REF
    config = json.loads((ref/'pt.json').read_text())['196-'+view]
    if any(not np.allclose(v,config[k]) for k,v in info.items()):
        raise ValueError('Mismatched PT camera')
    h,w = info['height'],info['width']
    spp = 8 if smoke else config['samples']
    meta = dict(camera=info,model=key,view=view,options=options,spp=spp)
    print(key,view,w,h,spp,flush=True)
    for kind in ('coverage','lit'):
        primary = kind=='coverage'
        asset = VIS_ONLY if key.endswith('0') else ASSET
        graph = cedar_graph(app.create_render_graph('Cedar-'+kind),asset,primary=primary)
        graph.mark_output('Accumulate.output')
        if primary:
            graph.mark_output('GPIS.color')
            graph.mark_output('GPIS.normalDepth')
        app.render_graph = graph
        gp = graph.get_pass('GPIS')
        gp.set_properties(options)
        for k,v in options.items():
            if str(gp.properties[k])!=str(v):
                raise RuntimeError(f'{k} failed to apply')
        meta[kind] = profile(app,8 if smoke else 96)
        gp.set_properties(dict(seed=seed))
        graph.get_pass('Accumulate').reset()
        previous = 0.
        frames = []
        if primary:
            signature = hashlib.sha256()
            sums = np.zeros((h,w,15),np.float64)
        for k in range(1,9):
            for _ in range(spp//8):
                app.frame()
                if primary:
                    rgba = read(graph,'GPIS.color',h,w)
                    guide = read(graph,'GPIS.normalDepth',h,w)
                    hit = rgba[...,3]>0
                    if not np.array_equal(hit,guide[...,3]>=0):
                        raise ValueError('Inconsistent primary hit data')
                    signature.update(rgba.tobytes())
                    signature.update(guide[...,3].tobytes())
                    sums += features(hit,guide[...,:3],rgba[...,:3])
            frame = read(graph,'Accumulate.output',h,w)
            total = (frame[...,3] if primary else frame[...,:3]).astype(np.float64)*k
            frames.append(total-previous)
            previous = total
        batches = np.array(frames,dtype=np.float32)
        if not np.isfinite(batches).all() or batches.std()==0:
            raise ValueError('Invalid output')
        if primary:
            np.testing.assert_allclose(sums[...,0]/spp,batches.mean(0),atol=2.e-5)
            meta['primary_sha256'] = signature.hexdigest()
            np.save(out/'features.npy',sums/spp)
        np.save(out/(kind+'.npy'),batches)
        print(key,view,kind,batches.mean(),'ms',meta[kind]['median_ms'],flush=True)
    (out/'capture.json').write_text(json.dumps(meta,indent=2,allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=OUT)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--model',choices=[*'ABCD','C0','D0'])
    p.add_argument('--control',action='store_true',help='Render C0/D0 with the visibility-only single GP')
    p.add_argument('--view',choices=['whole','detail'])
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args = p.parse_args()
    work = args.work.resolve()
    if args.worker:
        return capture(work,args.model,args.view,args.smoke)
    if (not args.model and not args.control) or args.model in ('A','B'):
        pack(work)
    env = os.environ.copy()
    env.update(PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1')
    for k,path in [('PATH',RELEASE),('PYTHONPATH',RELEASE/'python')]:
        env[k] = os.pathsep.join([str(path),env.get(k,'')])
    for view in ([args.view] if args.view else ['whole','detail']):
        for model in ([args.model] if args.model else (['C0','D0'] if args.control else 'ABCD')):
            cmd = [sys.executable,'-B',__file__,'--worker','--work',str(work),'--view',view,'--model',model]
            subprocess.run(cmd+(['--smoke'] if args.smoke else []),check=True,cwd=ROOT,env=env)


if __name__=='__main__':
    main()
