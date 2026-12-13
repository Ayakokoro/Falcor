"""Run with Mogwai --headless --script. Use the full PBRT frame 90 film gate."""
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from falcor import RenderGraph, createPass, float3

bakes = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
out = bakes / "comparison" / "frame90-1024spp"
out.mkdir(parents=True, exist_ok=True)
status = out / "falcor-progress.json"
def report(**values):
    temp = status.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2))
    temp.replace(status)

try:
    packages = Path(os.getenv("MOANA_PACKAGES", "C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    sys.path.append(str(packages))
    numpy_libs = os.add_dll_directory(str(packages / "numpy.libs"))
    import numpy as np
    source = Path(os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4")) / "island.pbrt"
    header = source.read_text(encoding="utf8").split("# shotCam")[0]
    def values(name):
        return np.fromstring(re.search(r'"[^"]+ '+name+r'"\s*\[([^\]]+)\]',header)[1], sep=" ")
    eye, target, up = np.fromstring(header.split('LookAt')[1].split('Camera')[0], sep=" ").reshape(3,3)
    w, h = int(values("xresolution")[0]), int(values("yresolution")[0])
    x0,x1,y0,y1 = values("screenwindow")
    fov = float(values("fov")[0])
    focus = float(values("focaldistance")[0])
    radius = float(values("lensradius")[0])
    assert (w,h)==(1920,804) and x0==-x1 and y0==-y1 and "Scale -1 1 1" in header
    spp = 1024
    full_h = 1080
    top = (full_h-h)//2
    half_y = y1 * full_h / h
    aspect = x1 / half_y
    tan_y = math.tan(math.radians(fov)/2) * half_y
    def unit(x): return x / np.linalg.norm(x)
    def vec(x): return float3(float(x[0]),float(x[1]),float(x[2]))
    forward = unit(target-eye)
    right = unit(np.cross(forward,up))
    vertical = np.cross(right,forward)
    # Shift the eye on the lens disk once per sample and aim at the focus plane.
    focus_point = eye + focus * forward
    report(phase="loading", spp=0)
    m.ui=False
    m.loadScene(str(bakes/"camera"/"camera.pyscene"))
    cam=m.scene.camera
    cam.position,cam.target,cam.up=vec(eye),vec(focus_point),vec(up)
    cam.nearPlane=2.0
    cam.farPlane=100000.0
    cam.focalDistance=focus
    cam.apertureRadius=0.0
    settings=m.scene.renderSettings
    settings.useAnalyticLights=False
    settings.useEmissiveLights=False
    settings.useEnvLight=True
    m.scene.renderSettings=settings
    graph=RenderGraph("Moana frame 90")
    graph.addPass(createPass("RayMarchingPass", dict(voxelScene=str(bakes/"scene.json"),
        outputResolution=0, drawMode=0, maxBounce=0, showEnvironmentBackground=True)), "Ray")
    acc=createPass("AccumulatePass",dict(precisionMode="Double",autoReset=False,enabled=True,
        outputFormat="RGBA32Float",outputSize="Fixed",fixedOutputSize=[w,full_h]))
    graph.addPass(acc,"Average")
    graph.addEdge("Ray.color","Average.input")
    graph.markOutput("Average.output")
    m.addGraph(graph)
    m.setActiveGraph(graph)
    cam.aspectRatio=float(aspect)
    cam.focalLength=cam.frameHeight / (2*tan_y)
    for _ in range(4): renderFrame()
    cam.aspectRatio=float(aspect)
    cam.focalLength=cam.frameHeight / (2*tan_y)
    renderFrame()
    def check():
        if abs(cam.aspectRatio-aspect)>1e-5 or abs(cam.frameHeight/(2*cam.focalLength)-tan_y)>1e-5:
            raise RuntimeError("Camera gate changed")
    check()
    info=dict(film=[w,h], eye=eye.tolist(),target=target.tolist(),up=up.tolist(),fov=fov,
              screenwindow=[x0,x1,y0,y1],lensRadius=radius,focus=focus,fullFrame=[w,full_h],
              overscanRows=[top,top+h],aspect=cam.aspectRatio,focalLength=cam.focalLength,
              frameHeight=cam.frameHeight,source=str(source),samples=spp)
    (out/"camera.json").write_text(json.dumps(info,indent=2))
    acc.reset()
    start=time.perf_counter()
    for i in range(spp):
        # Interleaved strata keep intermediate images representative of the aperture.
        r = radius*math.sqrt((((i*683)%spp)+0.5)/spp)
        theta = i*2.399963229728653
        cam.position=vec(eye + r*(math.cos(theta)*right+math.sin(theta)*vertical))
        renderFrame()
        if i+1 in (1,32,256,spp):
            check()
            rgb=graph.get_output("Average.output").to_numpy().reshape(full_h,w,4)[top:top+h,:,:3].copy()
            if not np.isfinite(rgb).all() or np.ptp(rgb)<0.05:
                raise RuntimeError("Invalid image")
            np.save(out/("voxel-linear.npy" if i+1==spp else "voxel-preview.npy"),rgb)
        if i==0 or (i+1)%32==0:
            report(phase="complete" if i+1==spp else "rendering",spp=i+1,
                   seconds=round(time.perf_counter()-start,2),mean=float(rgb.mean()))
except BaseException:
    report(phase="error",detail=traceback.format_exc())
exit()
