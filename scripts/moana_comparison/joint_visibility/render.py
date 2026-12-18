"""Run from the experiment's headless Mogwai."""
from pathlib import Path
import runpy,sys,os,time,json,traceback
repo=Path(__file__).resolve().parents[3]
study=repo/'captures/moana-joint'
out=Path(os.environ['JOINT_OUT'])
try:
    packages=Path('C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages')
    sys.path.append(str(packages))
    lib=os.add_dll_directory(str(packages/'numpy.libs'))
    import numpy as np
    m.ui=False
    boot=Path('C:/Users/user/MoanaVoxelBakes/full-island/open_hybrid.py')
    runpy.run_path(str(boot),init_globals={'m':m,'moana_native':True,'moana_subset':out/'scene.json'})
    g=m.activeGraph
    g.markOutput('Average.output')
    m.scene.camera=next(c for c in m.scene.cameras if c.name=='M1 - Forest coast 1 to 1')
    cam=m.scene.camera
    cam.aspectRatio=1280/540
    cam.nearPlane=65536.
    ray=g.get_pass('Ray')
    assert ray.properties['lambertDiffuse']
    n=int(os.environ.get('JOINT_SPP','512'))
    modes={'off':(2,0),'ratio':(3,0),'raw':(2,1),'exp':(2,2),'shared':(2,3),'mask':(1,0)}
    def flush():
        return g.get_output('Average.output').to_numpy().reshape(540,1280,4)[352:448,736:864,:3].copy()
    for _ in range(16):renderFrame()
    flush()
    jobs=[(light,tag,kind) for light,tag in enumerate(('normal','front','side','back'))
          if tag in os.environ['JOINT_LIGHTS'].split(',') for kind in os.environ['JOINT_MODES'].split(',')]
    timings={job:[] for job in jobs}
    rng=np.random.RandomState(37)
    for trial in range(int(os.environ['JOINT_ROUNDS'])):
        if trial>0:rng.shuffle(jobs)
        for light,tag,kind in jobs:
            internal,model=modes[kind]
            ray.set_properties({'internalVisibilityMode':internal,'jointMode':model,'jointLight':light,'jointSeed':0})
            for _ in range(8):renderFrame()
            assert ray.properties['jointMode']==model and ray.properties['jointLight']==light
            assert ray.properties['internalVisibilityMode']==internal
            flush()
            g.get_pass('Average').reset()
            start=time.perf_counter()
            for _ in range(n):renderFrame()
            img=flush()
            elapsed=time.perf_counter()-start
            print('Measured',tag,kind,n,elapsed,img.min(),img.max(),img.mean(),flush=True)
            assert np.isfinite(img).all() and np.ptp(img)>.001
            path=out/(tag+'-'+kind)
            if trial==0:np.save(path.with_suffix('.npy'),img)
            else:np.testing.assert_allclose(np.load(path.with_suffix('.npy')),img,rtol=0.,atol=1.e-6)
            times=timings[light,tag,kind]
            times.append(elapsed)
            med=float(np.median(times))
            path.with_suffix('.json').write_text(json.dumps(dict(samples=n,seconds=med,round_seconds=times,frame_ms=med*1000/n,light=tag,mode=kind,seed=8,near=65536,crop=[736,352,128,96],synchronized_readback=True),indent=2))
    (out/'status.txt').write_text('ok')
except BaseException:
    (out/'status.txt').write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
exit()
