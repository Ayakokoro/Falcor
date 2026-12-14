"""Executed by Mogwai. Match frame indices across the three visibility estimates."""
import os, sys, json, traceback, math
from pathlib import Path
from falcor import *

job=Path(os.environ["AREA_STUDY"])
try:
    deps=Path("C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages")
    sys.path.append(str(deps))
    dlls=os.add_dll_directory(str(deps/"numpy.libs"))
    import numpy as np
    cfg=json.loads((job/"cfg.json").read_text())
    n=cfg["n"]
    m.ui=False
    m.loadScene(str(job/"light.pyscene"))
    camera=m.scene.camera
    camera.aspectRatio=1.
    settings=m.scene.renderSettings
    settings.useEnvLight=False
    settings.useEmissiveLights=False
    settings.useAnalyticLights=True
    m.scene.renderSettings=settings
    assert not m.scene.envMap and len(m.scene.lights)==1
    sun=list(m.scene.lights)[0]
    def xyz(v):return [v.x,v.y,v.z]
    np.testing.assert_allclose(xyz(sun.intensity),[math.pi]*3,atol=1e-6)
    graph=RenderGraph("Visibility")
    passes={}
    for name,mode in cfg.get("modes", (("off",2),("mask",1),("ratio",3))):
        ray=createPass("RayMarchingPass",dict(cfg["params"],internalVisibilityMode=mode))
        graph.addPass(ray,name)
        acc=createPass("AccumulatePass",dict(enabled=True,autoReset=False,precisionMode="Double",outputFormat="RGBA32Float"))
        graph.addPass(acc,name+"Acc")
        graph.addEdge(name+".color",name+"Acc.input")
        graph.markOutput(name+"Acc.output")
        passes[name]=acc
    m.addGraph(graph)
    m.setActiveGraph(graph)
    for key,d in cfg["angles"].items():
        sun.direction=float3(*d)
        for _ in range(cfg["warmup"]):renderFrame()
        for prop in ("position","target","up","frameWidth","frameHeight","aspectRatio","focalLength","apertureRadius"):
            v=getattr(camera,prop)
            if prop in ("position","target","up"):v=xyz(v)
            np.testing.assert_allclose(v,cfg["camera"][prop],atol=1e-6,rtol=0)
        np.testing.assert_allclose(xyz(sun.direction),d,atol=1e-6,rtol=0)
        for acc in passes.values():acc.reset()
        for _ in range(cfg["spp"]):renderFrame()
        for name in passes:
            tex=graph.get_output(name+"Acc.output")
            np.save(job/(key+"-"+name+".npy"),np.asarray(tex.to_numpy()).reshape(n,n,4)[:,:,:3].copy())
    (job/"status.txt").write_text("ok")
except BaseException:
    (job/"status.txt").write_text(traceback.format_exc())
exit()
