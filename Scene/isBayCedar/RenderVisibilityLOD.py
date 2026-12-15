"""Compare the two independently fitted Bay Cedar levels at one voxel per pixel.

Run 'pt', 'coverage', and 'lit' separately in Falcor's Release Python environment.
PT reuses each primary triangle hit for its color and its coverage reference.
"""
import argparse
import json
from pathlib import Path

import falcor as f
import numpy as np

from RenderGPIS import CAMERA, cedar_graph
from RenderPT import HERE, OUTPUT

DEST = OUTPUT / 'visibility-lod'
LEVELS = (385, 196)
CAMERAS = {'whole': ((-16.5, 22.35, 0.), 29.4), 'detail': ((-33., 30.6, 8.), 161.)}
FRAME_HEIGHT = 24.
SEED = 20261024
BATCHES = 8


def xyz(v):
    return np.array([v.x, v.y, v.z], dtype=np.float64)


def configure(app, model, n, view, margin):
    cam = app.scene.camera
    target, focal = CAMERAS[view]
    cam.target = f.float3(*target)
    cam.focalLength = focal
    pos, aim = xyz(cam.position), xyz(cam.target)
    distance = float(np.linalg.norm(aim-pos))
    h = float(np.max(np.diff(model['bounds'], axis=0))) / (n-7)
    span = distance * FRAME_HEIGHT / cam.focalLength
    k = max(1, round(span/(5*h)))
    w, height = k*8, k*5
    # A one-pixel guard band supplies the tent footprint at the image border.
    # Widening the sensor and the frame together preserves every interior ray.
    app.resize_frame_buffer(w + 2*margin, height + 2*margin)
    cam.frameHeight = FRAME_HEIGHT*(height+2*margin)/height
    cam.aspectRatio = (w+2*margin)/(height+2*margin)
    return dict(width=w, height=height, voxel_size=h, pixel_size=span/height,
                voxel_in_pixels=h*height/span, position=pos.tolist(), target=aim.tolist(),
                up=xyz(cam.up).tolist(), target_depth=distance, focal_length=cam.focalLength)


def jitter(pos, info):
    """Recover Falcor's common subpixel offset from projected mesh positions."""
    h, w = pos.shape[:2]
    # A deterministic subset is enough since the camera pattern is shared by all pixels.
    stride = max(1, h//28)
    p = pos[::stride,::stride,:3]
    row, col = np.nonzero(p[...,1]>1.e-4)
    if len(row)<5:
        raise ValueError('Too few on-screen triangle hits to verify the camera')
    origin = np.asarray(info['position'])
    forward = (info['target']-origin)/info['target_depth']
    right = np.cross(forward,info['up'])
    right /= np.linalg.norm(right)
    down = np.cross(forward,right)
    q = p[row,col]-origin
    scale = info['height']*info['focal_length']/FRAME_HEIGHT/(q@forward)
    offsets = np.stack(((q@right)*scale+(w-1)/2-col*stride,
                        (q@down)*scale+(h-1)/2-row*stride))
    shift = np.median(offsets,axis=1)
    if np.max(np.abs(shift))>.501 or np.percentile(np.abs(offsets-shift[:,None]),99)>.002:
        raise RuntimeError(f'Unexpected pinhole projection or nonuniform frame jitter: {shift}')
    return shift


def tent(frame, dx, dy):
    # A sample offset right/down also contributes to its right/lower neighbor.
    sx, sy = (1 if d<0 else -1 for d in (dx,dy))
    a = (1-abs(dx))*frame[:,1:-1] + abs(dx)*frame[:,1+sx:frame.shape[1]-1+sx]
    return (1-abs(dy))*a[1:-1] + abs(dy)*a[1+sy:a.shape[0]-1+sy]


def mesh_graph(app, key):
    graph = app.create_render_graph('CedarLODMesh-'+key)
    graph.create_pass('Mesh','GBufferRT',dict(samplePattern='Stratified',sampleCount=256))
    graph.create_pass('PT','PathTracer',dict(samplesPerPixel=1,maxSurfaceBounces=12,useRussianRoulette=True))
    graph.add_edge('Mesh.vbuffer','PT.vbuffer')
    graph.add_edge('Mesh.viewW','PT.viewW')
    graph.mark_output('PT.color')
    graph.mark_output('Mesh.posW')
    app.render_graph = graph
    return graph


def capture_mesh(app, graph, info, spp, stem):
    w, h = info['width'], info['height']
    shape = (h+2,w+2,4)
    sums = np.zeros((2,h,w,4), np.float64)
    offsets = []
    # The camera advances before GBufferRT installs its pattern and inverse frame size.
    # Discard the frame that still uses the preceding camera's jitter scale.
    app.frame()
    for i in range(spp):
        app.frame()
        pos = graph.get_output('Mesh.posW').to_numpy().reshape(shape)
        frame = graph.get_output('PT.color').to_numpy().reshape(shape).astype(np.float32,copy=True)
        # Sky and the floor have zero world-space y. GPIS coverage has no ground.
        frame[...,3] = (pos[...,1]>1.e-4)
        offset = jitter(pos,info)
        offsets.append(offset)
        sums[0] += frame[1:-1,1:-1]
        sums[1] += tent(frame,*offset)
        if i==0 or (i+1)%128==0:
            print(stem.name,i+1,'mesh',sums[1].mean((0,1))/(i+1),flush=True)
    if not np.isfinite(sums).all() or not 0 < sums[1,:,:,3].mean()/spp < 1:
        raise ValueError('Invalid mesh reference')
    np.savez(stem.with_suffix('.npz'),box=sums[0]/spp, tent=sums[1]/spp, offsets=offsets)


def asset(n, label):
    if label=='prior':
        return OUTPUT/f'cedar-{n}.vdb'
    level = 385 if label=='fine' else n
    folder = 'visibility-fit' if level==385 else f'visibility-fit-{level}'
    return OUTPUT/folder/f'cedar-fit-{level}.vdb'


def capture_gpis(app, graph, info, path, mode, spp, stem, seed=SEED):
    gp = graph.get_pass('GPIS')
    gp.set_properties(dict(sdfFile=str(path.resolve(strict=True)),seed=seed))
    if Path(gp.properties['sdfFile']).resolve()!=path.resolve():
        raise RuntimeError(f'Failed to load {path}')
    graph.get_pass('Accumulate').reset()
    h,w = info['height'], info['width']
    batch_size = spp//BATCHES
    prev = 0.
    batches = []
    for k in range(1,BATCHES+1):
        for _ in range(batch_size):
            app.frame()
        rgba = graph.get_output('Accumulate.output').to_numpy().reshape(h,w,4)
        running = (rgba[...,3] if mode=='coverage' else rgba[...,:3]).astype(np.float64)*k
        batches.append(running-prev)
        prev = running
        if k==1 or k%4==0:
            print(stem.name,k*batch_size,'spp',running.mean((0,1))/k,flush=True)
    batches=np.array(batches,dtype=np.float32)
    if not np.isfinite(batches).all() or batches.std()==0:
        raise ValueError('Invalid GPIS samples')
    if mode=='coverage' and (batches.min() < -1e-5 or batches.max() > 1.00001):
        raise ValueError('Invalid GPIS mask')
    np.save(stem.with_suffix('.npy'),batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('pt','lit','coverage'))
    parser.add_argument('--samples',type=int,default=256)
    parser.add_argument('--detail-check',action='store_true',
                        help='Recheck 40 x 25 with more samples and a second GPIS seed sequence')
    parser.add_argument('--out',type=Path,default=DEST)
    args = parser.parse_args()
    if args.samples<=0 or args.samples%256:
        parser.error('Use a positive multiple of 256 for complete stratification cycles.')
    out = args.out/'check' if args.detail_check else args.out
    out.mkdir(exist_ok=True,parents=True)
    model = json.loads((HERE/'geometry/model.json').read_text(encoding='utf-8'))
    is_mesh = args.mode=='pt'
    app = f.Testbed(width=640,height=400,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    if is_mesh:
        app.load_scene(HERE/'isBayCedar.pyscene',build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
        if app.scene.stats['instancedTriangleCount'] != model['triangles']+2:
            raise RuntimeError('Incomplete mesh scene')
    else:
        app.load_scene(CAMERA)
        graph = cedar_graph(app.create_render_graph('CedarLODGPIS'),asset(385,'fitted'),primary=args.mode=='coverage')
        graph.mark_output('Accumulate.output')
        app.render_graph = graph
    configs = {}
    for n in LEVELS:
        labels = ['fitted','prior'] + (['fine'] if n==196 else [])
        for view in CAMERAS:
            if args.detail_check and (n!=196 or view!='detail'):
                continue
            key = f'{n}-{view}'
            info = configure(app,model,n,view,int(is_mesh))
            configs[key] = dict(info,samples=args.samples)
            print(key,info,flush=True)
            if is_mesh:
                graph = mesh_graph(app, key)
                capture_mesh(app,graph,info,args.samples,out/(key+'-pt'))
            else:
                for label in labels:
                    capture_gpis(app,graph,info,asset(n,label),args.mode,args.samples,
                                 out/f'{key}-{label}-{args.mode}',SEED+98765 if args.detail_check else SEED)
    (out/(args.mode+'.json')).write_text(json.dumps(configs,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
