"""Inside the isolated headless Mogwai process. See density_render.py."""
import os, sys, json, time, traceback, runpy
from pathlib import Path
from falcor import *

case = os.environ['JOINT_CASE']
ground = os.environ['DENSITY_GROUND']
dense_only = os.environ.get('DENSE_ONLY')=='1'
repo = Path(__file__).resolve().parents[3]
previous = repo/'captures/moana-mask-projection'/case
out = Path(os.environ['DENSITY_RENDER'])
status = out/(ground+'-status.txt')
try:
    packages = Path('C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages')
    sys.path.append(str(packages))
    dlls = os.add_dll_directory(str(packages/'numpy.libs'))
    import numpy as np
    m.ui = False
    cfg = previous/'variants/mask'/('cluster-'+ground+'.json')
    boot = Path('C:/Users/user/MoanaVoxelBakes/full-island/open_hybrid.py')
    runpy.run_path(str(boot), init_globals={'m':m, 'moana_native':True, 'moana_subset':cfg})
    g = m.activeGraph
    g.markOutput('Average.output')
    m.scene.camera = next(c for c in m.scene.cameras if c.name=='M1 - Forest coast 1 to 1')
    m.scene.camera.aspectRatio = 1280/540
    m.scene.camera.nearPlane = 65536.
    ray, acc = g.get_pass('Ray'), g.get_pass('Average')
    spp, warm = 512, 8
    left, top = (736,352) if case=='original' else (864,224)
    def grab():
        return g.get_output('Average.output').to_numpy().reshape(540,1280,4)[top:top+96,left:left+128,:3].copy()
    for _ in range(16): renderFrame()
    assert ray.properties['lambertDiffuse']
    for i, tag in enumerate(['normal','front','side','back'] if case=='original' and not dense_only else [ground]):
        for model, mode in enumerate(['32','off','128','512'] if dense_only else ['off','32','128','512']):
            props = dict(jointMode=model, internalVisibilityMode=1 if model or dense_only else 2, jointLight=i, jointSeed=0)
            ray.set_properties(props)
            for _ in range(warm): renderFrame()
            for key in ('jointMode','internalVisibilityMode','jointLight'):
                assert ray.properties[key] == props[key]
            grab()
            acc.reset()
            start = time.perf_counter()
            for _ in range(spp): renderFrame()
            image = grab()
            dt = time.perf_counter()-start
            assert np.isfinite(image).all() and image.max()>0
            if not model: baseline=image
            if mode=='off': off=image
            if dense_only and mode=='off': assert (baseline-off).max()<2.e-6
            if not dense_only or model: assert (image-off).max()<2.e-6
            samples = int(mode) if mode!='off' else 0
            info = dict(scene=case, light=tag, mode=mode, seconds=dt, samples=spp, seed=warm,
                        surface_samples=samples, directions=16, lambertDiffuse=True,
                        internalVisibilityMode=props['internalVisibilityMode'], jointMode=model,
                        record_bytes=(2*samples+4) if samples else 0, crop=[left,top,128,96])
            if dense_only: info.update(dense_threshold=100000,other_samples=32)
            if (mode=='32' if dense_only else model<=1):
                old = np.load(previous/'render'/(tag+('-area.npy' if mode=='32' else '-off.npy')))
                diff = image.astype(float)-old
                info.update(control_rmse=float(np.sqrt((diff**2).mean())), control_max=float(abs(diff).max()))
                assert info['control_max'] < 2.e-6, info
            base = out/(tag+'-'+mode)
            np.save(base.with_suffix('.npy'),image)
            base.with_suffix('.json').write_text(json.dumps(info, indent=2))
            print('Measured', case, tag, mode, dt, image.mean(), info.get('control_rmse'), flush=True)
    status.write_text('ok')
except BaseException:
    status.write_text(traceback.format_exc(), encoding='utf8')
    print(traceback.format_exc(), flush=True)
exit()
