"""Select a second M1 Bay Cedar patch and reproduce its PBRT and joint-BVH inputs."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time
import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = REPO / 'captures/moana-transfer/moana'
OLD = REPO / 'captures/moana-shrub-512'
PREV = REPO / 'captures/moana-joint/bake'
OUT = HERE / 'bake'
ROOT = Path(json.loads((PREV/'command.json').read_text())[3])
PRIMS = [250, 247, 248, 442, 444, 246]
CROP = (864,992,224,320)
TAGS = ('normal','black')
EYE = np.array([-230611.752,302696.22,207282.57])


def unit(x):
    return x / np.linalg.norm(x)


def prepare():
    OUT.mkdir(exist_ok=True)
    path = ROOT / 'isDunesB/xgTreeFill/isDunesB_xgTreeFill.pbrt'
    source = path.read_text(encoding='utf-8')
    entries = dict(re.findall(r'# xgPrim(\d+)_xgTreeFill\s+(AttributeBegin.*?AttributeEnd)',source,re.S))
    scene = ['WorldBegin', 'Include "materials.pbrt"', 'Include "isBayCedarA1/objects.pbrt"',
             'AttributeBegin','Import "isDunesB/xgTreeFill/isBayCedarA1_geometry.pbrt"','AttributeEnd']
    forward = unit(np.array([2020.,400.,-2180.])-EYE)
    right = unit(np.cross(forward,[0.,1.,0.]))
    up = np.cross(right, forward)
    previous = (OLD / 'cluster.pbrt').read_text()
    centers = []
    pixels = []
    for idx in PRIMS:
        text = entries[str(idx)]
        assert text not in previous and 'ObjectInstance "isBayCedarA1-DunesB"' in text
        scene.extend([f'# xgPrim{idx}_xgTreeFill',text])
        t = np.array(re.search(r'Transform \[([^\]]+)\]', text).group(1).split(),float).reshape(4,4)
        center = (np.array([12.,20.,-3.,1.])@t)[:3]
        d = center - EYE
        pix = np.array([640.,270.])+np.array([d@right,-(d@up)])*47250./(d@forward)
        assert CROP[0]+10<pix[0]<CROP[1]-10 and CROP[2]+10<pix[1]<CROP[3]-10
        centers.append(center)
        pixels.append(pix.tolist())
    (HERE/'cluster.pbrt').write_text('\n'.join(scene)+'\n')
    metadata = dict(source=path.as_posix(), object='isBayCedarA1-DunesB', xgPrims=PRIMS,
                    approximate_centers=pixels, pixelbounds=CROP, camera='M1', lighting='native', spp=512)
    (HERE/'selection.json').write_text(json.dumps(metadata,indent=2)+'\n')
    # Same four center probes as in the original experiment, rotated to the
    # new patch. Only the native sky and six emitters are used for images.
    v = unit(EYE-np.mean(centers,axis=0))
    h = unit(np.cross([0.,1.,0.],v))
    a = unit(np.cross(v,h))
    np.array([v,v,unit(h+0.4*a),-0.5*v+np.sqrt(.75)*a],dtype='<f4').tofile(OUT/'lights.f32')
    for tag in TAGS:
        key = f'cluster-{tag}.json'
        manifest = json.loads((OLD/key).read_text())
        manifest['prototypes'][0]['file'] = (OUT/'cluster.bin').as_posix()
        (HERE/key).write_text(json.dumps(manifest,indent=2)+'\n')
        entries = (OLD/f'cluster-entries-{tag}.txt').read_text().splitlines()
        assert Path(entries[1])==OLD/'cluster.pbrt' and len(entries)==3
        entries[1]=str(HERE/'cluster.pbrt')
        (HERE/f'cluster-entries-{tag}.txt').write_text('\n'.join(entries)+'\n')
        src = OLD/f'cluster-pb-{tag}.pbrt'
        text = src.read_text().replace('736 864 352 448',' '.join(map(str,CROP)))
        dst = HERE/src.name
        text = text.replace(src.with_suffix('.exr').as_posix(),dst.with_suffix('.exr').as_posix())
        assert dst.with_suffix('.exr').as_posix() in text and '"integer pixelsamples" [ 512 ]' in text
        dst.write_text(text)
    print(metadata, flush=True)


def bake():
    args = json.loads((PREV/'command.json').read_text())
    args[1] = str(HERE/'cluster.pbrt')
    if '--tile-checkpoints' in args:
        i = args.index('--tile-checkpoints')
        del args[i:i+2]
    for key,val in [('--tmp-dir',OUT/'scratch'), ('-o',OUT/'cluster.bin'),
                    ('--clip-tile-size',1), ('--tile-workers',4)]:
        args[args.index(key)+1] = str(val)
    (OUT/'nodes').mkdir(exist_ok=True)
    (OUT/'command.json').write_text(json.dumps(args,indent=2)+'\n')
    t0=time.perf_counter()
    with (OUT/'bake.log').open('wb') as log:
        subprocess.run(args,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True,
                       env=dict(os.environ,LSV_JOINT_DIRECTORY=str(OUT)))
    (OUT/'elapsed.txt').write_text(str(time.perf_counter()-t0))


def pack():
    sys.path.insert(0,str(REPO/'LargeSceneVoxelization/scripts'))
    import joint_bvh
    joint_bvh.out = OUT
    joint_bvh.pack()
    joint_bvh.verify()
    assert (OUT/'directions.f32').read_bytes()==(PREV/'directions.f32').read_bytes()


def reference():
    import OpenEXR
    exe = REPO / 'build/moana-batch-pbrt/moana-pbrt.exe'
    dirs = ['E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin',
            str(REPO/'LargeSceneVoxelization/build/Release')]
    times = {}
    for tag in TAGS:
        entries = HERE/f'cluster-entries-{tag}.txt'
        scene = HERE/f'cluster-pb-{tag}.pbrt'
        env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=str(ROOT),
                   PATH=os.pathsep.join([*dirs,os.environ['PATH']]))
        t0=time.perf_counter()
        with scene.with_suffix('.log').open('wb') as log:
            subprocess.run([exe,'--render-coord-sys','world','--nthreads','16',scene],
                           env=env,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
        elapsed=time.perf_counter()-t0
        image=OpenEXR.File(str(scene.with_suffix('.exr')))
        hdr=image.header()
        old=OpenEXR.File(str((OLD/scene.name).with_suffix('.exr'))).header()
        for key in ['worldToCamera','worldToNDC','displayWindow','samplesPerPixel']:
            np.testing.assert_array_equal(hdr[key],old[key])
        np.testing.assert_array_equal(hdr['dataWindow'],[[864,224],[991,319]])
        rgb=image.channels()['RGB'].pixels
        assert hdr['samplesPerPixel']==512 and rgb.shape==(96,128,3) and np.isfinite(rgb).all()
        times[tag] = dict(wall_s=elapsed,render_s=hdr['renderTimeSeconds'],threads=16,
                          mean_rgb=rgb.mean((0,1),dtype=np.float64).tolist())
        print(tag,times[tag],flush=True)
        (HERE/'timing.json').write_text(json.dumps(times,indent=2)+'\n')


if __name__=='__main__':
    for action in sys.argv[1:]:
        dict(prepare=prepare,bake=bake,pack=pack,reference=reference)[action]()
