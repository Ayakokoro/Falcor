"""Executed by the isolated transfer-test Mogwai runtime."""
from pathlib import Path
import os,sys,json,traceback,time,runpy
from falcor import *
case=os.environ['JOINT_CASE']
repo=Path(__file__).resolve().parents[3]
job=repo/'captures/moana-transfer'/case
out=job/'render'
try:
    packages=Path('C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages')
    sys.path.append(str(packages))
    lib=os.add_dll_directory(str(packages/'numpy.libs'))
    import numpy as np
    m.ui=False
    if case=='moana':
        boot=Path('C:/Users/user/MoanaVoxelBakes/full-island/open_hybrid.py')
        ground=os.environ.get('TRANSFER_GROUND','normal')
        runpy.run_path(str(boot),init_globals={'m':m,'moana_native':True,'moana_subset':job/('cluster-'+ground+'.json')})
        graph=m.activeGraph
        graph.markOutput('Average.output')
        m.scene.camera=next(c for c in m.scene.cameras if c.name=='M1 - Forest coast 1 to 1')
        cam=m.scene.camera
        cam.aspectRatio=1280/540
        cam.nearPlane=65536.
        ray=graph.get_pass('Ray')
        acc=graph.get_pass('Average')
        angles={ground:None}
        spp,warm=512,8
        def grab():
            return graph.get_output('Average.output').to_numpy().reshape(540,1280,4)[224:320,864:992,:3].copy()
    else:
        orig=repo/'build/voxel-area-comparison'/(case+'-64')
        cfg=json.loads((orig/'cfg.json').read_text())
        n=cfg['n']
        m.loadScene(str(orig/'light.pyscene'))
        cam=m.scene.camera
        cam.aspectRatio=1.
        settings=m.scene.renderSettings
        settings.useEnvLight=False
        settings.useEmissiveLights=False
        settings.useAnalyticLights=True
        m.scene.renderSettings=settings
        assert not m.scene.envMap and len(m.scene.lights)==1
        sun=list(m.scene.lights)[0]
        graph=RenderGraph('Moana basis transfer')
        props=dict(cfg['params'],voxelFile=str(job/'bake/cluster.bin'),internalVisibilityMode=2)
        ray=createPass('RayMarchingPass',props)
        graph.addPass(ray,'Ray')
        acc=createPass('AccumulatePass',dict(enabled=True,autoReset=False,precisionMode='Double',outputFormat='RGBA32Float'))
        graph.addPass(acc,'Average')
        graph.addEdge('Ray.color','Average.input')
        graph.markOutput('Average.output')
        m.addGraph(graph)
        m.setActiveGraph(graph)
        angles=cfg['angles']
        spp,warm=cfg['spp'],cfg['warmup']
        def grab():
            return graph.get_output('Average.output').to_numpy().reshape(n,n,4)[...,:3].copy()
    for _ in range(12):renderFrame()
    assert ray.properties['lambertDiffuse']
    modes={'off':(2,0),'mask':(1,0),'ratio':(3,0),'raw':(2,1),'exp':(2,2),'shared':(2,3)}
    for idx,(tag,d) in enumerate(angles.items()):
        if d is not None:
            sun.direction=float3(*d)
            for attr in ['position','target','up','frameWidth','frameHeight','aspectRatio','focalLength','apertureRadius']:
                value=getattr(cam,attr)
                if attr in ('position','target','up'):value=[value.x,value.y,value.z]
                np.testing.assert_allclose(value,cfg['camera'][attr],atol=1e-6,rtol=0)
        for mode,(internal,model) in modes.items():
            light=0 if d is None else idx+1
            ray.set_properties(dict(internalVisibilityMode=internal,jointMode=model,jointLight=light,jointSeed=idx*(spp+warm)))
            for _ in range(warm):renderFrame()
            assert ray.properties['jointMode']==model and ray.properties['jointLight']==light
            assert ray.properties['internalVisibilityMode']==internal
            grab()
            acc.reset()
            start=time.perf_counter()
            for _ in range(spp):renderFrame()
            rgb=grab()
            elapsed=time.perf_counter()-start
            assert np.isfinite(rgb).all() and rgb.max()>0
            p=out/(tag+'-'+mode)
            np.save(p.with_suffix('.npy'),rgb)
            info=dict(samples=spp,seconds=elapsed,light=tag,mode=mode,seed=idx*(spp+warm)+warm)
            if case!='moana' and mode in ('off','ratio','mask'):
                diff=rgb-np.load(orig/p.with_suffix('.npy').name)
                info.update(old_rmse=float(np.sqrt((diff**2).mean())),old_max_abs=float(np.abs(diff).max()))
            p.with_suffix('.json').write_text(json.dumps(info,indent=2))
            print('Measured',case,tag,mode,elapsed,rgb.mean(),info.get('old_rmse'),flush=True)
    (out/'status.txt').write_text('ok')
except BaseException:
    (out/'status.txt').write_text(traceback.format_exc())
    print(traceback.format_exc(),flush=True)
exit()
