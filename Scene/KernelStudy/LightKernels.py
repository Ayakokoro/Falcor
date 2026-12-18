"""Optional neutral diffuse comparison. No real-world material or texture inputs."""
import argparse
import time
import numpy as np
import falcor as f
from RenderKernels import ROOT, HERE, SEED, asset


def run(w,spp,names):
    app = f.Testbed(width=w,height=w,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("KernelShading")
    gp = graph.create_pass("GPIS","LatticeGPISPass",dict(cloudLODFile=asset(names[0]),
        cloudColor=f.float3(.65,.65,.65),sdfSunDirection=f.float3(-.64,.77,.46),
        sdfSunEnabled=True,sdfSunIrradiance=f.float3(4.8,4.8,4.8),sdfSunSkyScale=0.,
        seed=SEED,latticeSpacingInEll=.5,cloudPairSpacing=2,fieldBandSigma=3.,
        useRussianRoulette=True,russianRouletteStartBounce=1))
    graph.mark_output("GPIS.color")
    app.render_graph=graph
    app.load_scene(HERE/"Knot.pyscene")
    app.scene.camera.aspectRatio=1.
    for i,name in enumerate(names):
        if i:
            gp.set_properties(dict(cloudLODFile=asset(name),seed=SEED))
        start=time.perf_counter()
        level=np.zeros((w,w),dtype=np.float64)
        for j in range(spp):
            app.frame()
            frame=graph.get_output("GPIS.color").to_numpy().reshape(w,w,4)
            level += frame[:,:,0]
            if j==0 or (j+1)%64==0:
                print(name,j+1,round(time.perf_counter()-start,2),flush=True)
        level/=spp
        if not (np.isfinite(level).all() and level.max()>0 and level.min()>=0 and
                np.allclose(frame[:,:,0],frame[:,:,2])):
            raise RuntimeError("Expected a neutral, nonempty radiance image")
        np.savez_compressed(ROOT/(name+"_lit.npz"),radiance=level.astype(np.float32),spp=spp,width=w)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spp",type=int,default=384)
    p.add_argument("--width",type=int,default=320)
    p.add_argument("--kinds",nargs="+",default=["surface","medium"])
    p.add_argument("--modes",nargs="+",default=["one","w50","w90","w975"])
    args=p.parse_args()
    run(args.width,args.spp,[k+"_"+m for k in args.kinds for m in args.modes])
