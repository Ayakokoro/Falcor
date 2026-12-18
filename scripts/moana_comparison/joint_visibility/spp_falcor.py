"""Collect nested 1..512 spp checkpoints and a separate 4096 spp endpoint.

Uses the isolated density plugin and previously verified BVH masks.
Run python -B scripts/moana_comparison/joint_visibility/spp_falcor.py original moana
"""
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT/'captures/moana-spp'
DENSITY = ROOT/'captures/moana-density'
SIZES = (1,2,4,8,16,32,64,128,256,512)
BUDGETS = (32,128,512)
OFFSETS = (0,2048,8192,16384)


def capture(case, out):
    deps = Path('C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages')
    sys.path.append(str(deps))
    dlls = os.add_dll_directory(str(deps/'numpy.libs'))
    import numpy as np
    m.ui = False
    scene = ROOT/'captures/moana-mask-projection'/case/'variants/mask/cluster-normal.json'
    boot = Path('C:/Users/user/MoanaVoxelBakes/full-island/open_hybrid.py')
    runpy.run_path(str(boot), init_globals=dict(m=m,moana_native=True,moana_subset=scene))
    graph=m.activeGraph
    graph.markOutput('Average.output')
    m.scene.camera=next(c for c in m.scene.cameras if c.name=='M1 - Forest coast 1 to 1')
    m.scene.camera.aspectRatio=1280/540
    m.scene.camera.nearPlane=65536.
    ray,acc=graph.get_pass('Ray'),graph.get_pass('Average')
    x,y=(736,352) if case=='original' else (864,224)

    def read():
        return graph.get_output('Average.output').to_numpy().reshape(540,1280,4)[y:y+96,x:x+128,:3].copy()

    for _ in range(16):
        renderFrame()
    assert ray.properties['lambertDiffuse']
    assert acc.properties['maxFrameCount'] in (0,1024)
    rows=[]
    for idx,offset in enumerate(OFFSETS):
        for mode,budget in enumerate(BUDGETS,1):
            ray.set_properties(dict(jointMode=mode,internalVisibilityMode=1,jointLight=0,jointSeed=offset))
            for _ in range(8):
                renderFrame()
            assert ray.properties['jointMode']==mode and ray.properties['jointLight']==0
            read()
            acc.reset()
            done=0
            for spp in (SIZES if idx<3 else (4096,)):
                # open_hybrid caps the accumulation pass at 1024 frames.
                # Reset only the averaging pass between consecutive 512-frame blocks.
                if spp == 4096:
                    blocks = []
                    for _ in range(8):
                        acc.reset()
                        for frame in range(512):
                            renderFrame()
                        blocks.append(read())
                    assert all(not np.array_equal(blocks[j],blocks[i])
                               for i in range(8) for j in range(i))
                    a = np.mean(blocks, axis=0, dtype=np.float64)
                else:
                    for _ in range(spp-done):
                        renderFrame()
                    a=read()
                done=spp
                assert np.isfinite(a).all() and a.max()>0
                path=out/f'{budget}-{idx}-{spp}.npy'
                info=dict(path=path.name,spp=spp,mask_points=budget,crop=[x,y,128,96],first_frame=offset+8)
                if spp == 4096:
                    info['blocks'] = [512]*8
                if idx==0 and spp==512:
                    prev=np.load(DENSITY/case/'render'/f'normal-{budget}.npy')
                    info['max_replay_error']=float(abs(a-prev).max())
                    np.testing.assert_allclose(a,prev,rtol=0,atol=2.e-6)
                if idx in (1,2):
                    assert not np.array_equal(np.load(out/f'{budget}-0-{spp}.npy'),a)
                np.save(path,a)
                rows.append(info)
            print('Done',case,budget,idx,done,flush=True)
    (out/'frames.json').write_text(json.dumps(rows,indent=2))


if 'MOANA_SPP_CAPTURE' in os.environ:
    from falcor import *
    name=os.environ['MOANA_SPP_CAPTURE']
    target=STUDY/name/'falcor'
    try:
        capture(name,target)
        (target/'status.txt').write_text('ok')
    except BaseException:
        (target/'status.txt').write_text(traceback.format_exc(),encoding='utf8')
        print(traceback.format_exc(),flush=True)
    exit()
elif __name__=='__main__':
    import ctypes, subprocess, struct
    from density_render import RUNTIME
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    for case in sys.argv[1:] or ['original','moana']:
        assert case in ('original','moana')
        fit=DENSITY/case/'fit'
        assert not json.loads((fit/'receipt.json').read_text())['calibration']
        with (fit/'gpu.bin').open('rb') as f:
            assert struct.unpack('<32I',f.read(128))[19]==0
        out=STUDY/case/'falcor'
        out.mkdir(exist_ok=True,parents=True)
        status=out/'status.txt'
        status.write_text('running')
        args=[RUNTIME/'Mogwai.exe','--headless','--width','1280','--height','540',
              '--script',Path(__file__).resolve(),'--logfile',out/'mogwai.log']
        with (out/'stdout.log').open('wb') as log:
            p=subprocess.run(args,cwd=ROOT,env=dict(os.environ,MOANA_SPP_CAPTURE=case,JOINT_FIT=str(fit),
                             JOINT_CASE=case,FALCOR_DEVMODE='0'),stdout=log,stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        if p.returncode or status.read_text(encoding='utf8')!='ok':
            raise RuntimeError(case,p.returncode,status.read_text(encoding='utf8'))
        rows=json.loads((out/'frames.json').read_text())
        print(case,len(rows),'images, max replay error',max(i.get('max_replay_error',0) for i in rows),flush=True)
