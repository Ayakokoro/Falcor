"""Run in the isolated Mogwai process, reusing a single resident 68 B mask buffer."""
from pathlib import Path
import sys,os,json,time,traceback,runpy
from falcor import *
case=os.environ['MASK_CASE']
ground=os.environ['MASK_GROUND']
repo=Path(__file__).resolve().parents[3]
job=Path(os.environ['MASK_VARIANTS']).parent
assert job.name==case
slots=json.loads((job/'variants/receipt.json').read_text()).get('sampling',{})
out=job/'render'
status=out/(ground+'-status.txt')
try:
    deps=Path('C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages')
    sys.path.append(str(deps))
    dlls=os.add_dll_directory(str(deps/'numpy.libs'))
    import numpy as np
    m.ui=False
    origin=case=='original'
    tree=case in ('greasewood','cypress')
    primary=job/'variants/mask'
    if tree:
        orig=repo/'build/voxel-area-comparison'/(case+'-64')
        cfg=json.loads((orig/'cfg.json').read_text())
        m.loadScene(str(orig/'light.pyscene'))
        camera=m.scene.camera
        camera.aspectRatio=1.
        settings=m.scene.renderSettings
        settings.useEnvLight=False
        settings.useAnalyticLights=True
        settings.useEmissiveLights=False
        m.scene.renderSettings=settings
        assert not m.scene.envMap and len(m.scene.lights)==1
        sun=list(m.scene.lights)[0]
        g=RenderGraph('BVH paired mask study')
        ray=createPass('RayMarchingPass',dict(cfg['params'],voxelFile=str(primary/'cluster.bin'),internalVisibilityMode=2))
        acc=createPass('AccumulatePass',dict(enabled=True,autoReset=False,precisionMode='Double',outputFormat='RGBA32Float'))
        g.addPass(ray,'Ray')
        g.addPass(acc,'Average')
        g.addEdge('Ray.color','Average.input')
        g.markOutput('Average.output')
        m.addGraph(g)
        m.setActiveGraph(g)
        spp,warm=cfg['spp'],cfg['warmup']
        tags=list(cfg['angles'])
        def grab():
            return g.get_output('Average.output').to_numpy().reshape(64,64,4)[...,:3].copy()
    else:
        boot=Path('C:/Users/user/MoanaVoxelBakes/full-island/open_hybrid.py')
        runpy.run_path(str(boot),init_globals={'m':m,'moana_native':True,'moana_subset':primary/('cluster-'+ground+'.json')})
        g=m.activeGraph
        g.markOutput('Average.output')
        m.scene.camera=next(c for c in m.scene.cameras if c.name=='M1 - Forest coast 1 to 1')
        m.scene.camera.aspectRatio=1280/540
        m.scene.camera.nearPlane=65536.
        ray=g.get_pass('Ray')
        acc=g.get_pass('Average')
        spp,warm=512,8
        tags=['normal','front','side','back'] if origin else [ground]
        left,top=(736,352) if origin else (864,224)
        lights=np.fromfile(repo/'captures/moana-joint/lights.f32','<f4').reshape(4,3)
        def grab():
            return g.get_output('Average.output').to_numpy().reshape(540,1280,4)[top:top+96,left:left+128,:3].copy()
    for _ in range(16):renderFrame()
    assert ray.properties['lambertDiffuse']
    for j,tag in enumerate(tags):
        if tree:
            sun.direction=float3(*cfg['angles'][tag])
            for prop in ['position','target','up','frameWidth','frameHeight','aspectRatio','focalLength','apertureRadius']:
                value=getattr(camera,prop)
                if prop in ['position','target','up']:value=[value.x,value.y,value.z]
                np.testing.assert_allclose(value,cfg['camera'][prop],atol=1.e-6,rtol=0)
        seed=j*(spp+warm) if tree else 0
        baseline=None
        for slot,variant,mode in [('off',0,2),('mask',0,1),('paired',1,1),('bvh',2,1)]:
            name=slots.get(slot,slot)
            props=dict(maskVariant=variant,internalVisibilityMode=mode,studySeed=seed,
                       newPatch=case=='moana',studyLight=j if origin else 0)
            if origin:props['studyDirection']=float3(*lights[j].tolist())
            ray.set_properties(props)
            for _ in range(warm):renderFrame()
            for key in ['maskVariant','internalVisibilityMode','studyLight']:
                assert ray.properties[key]==props[key]
            grab()
            acc.reset()
            start=time.perf_counter()
            for _ in range(spp):renderFrame()
            a=grab()
            elapsed=time.perf_counter()-start
            assert np.isfinite(a).all() and a.max()>0
            if name=='off':baseline=a
            assert np.max(a-baseline)<2.e-6, (tag,name,np.max(a-baseline))
            path=out/(tag+'-'+name)
            np.save(path.with_suffix('.npy'),a)
            meta=dict(scene=case,light=tag,mode=name,seconds=elapsed,samples=spp,seed=seed+warm,
                       internalVisibilityMode=mode,variant=variant,record_bytes=68)
            if name in ('off','mask'):
                previous=repo/'captures/moana-joint/timed' if origin else repo/'captures/moana-transfer'/case/'render'
                diff=a-np.load(previous/path.with_suffix('.npy').name)
                meta.update(control_rmse=float(np.sqrt(np.mean(diff**2))),control_max=float(abs(diff).max()))
            path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
            print('Measured',case,tag,name,elapsed,a.mean(),meta.get('control_rmse'),flush=True)
    status.write_text('ok')
except BaseException:
    status.write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
exit()
