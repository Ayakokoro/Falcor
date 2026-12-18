"""Capture Falcor GPIS primary hits. Return before any BSDF, material or light evaluation."""
from pathlib import Path
import json
import os
import falcor as f

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"build/kernel-study"
SEED = 20261024


def asset(name):
    return str((ROOT/"fields"/(name+".cloudpair")).resolve(strict=True))


def make_graph(graph, name, seed, band, spacing=.5):
    graph.create_pass("GPIS","LatticeGPISPass",dict(
        cloudLODFile=asset(name),seed=seed,sdfPrimaryNormals=True,
        fieldBandSigma=band,cloudPairSpacing=2,latticeSpacingInEll=spacing))
    graph.mark_output("GPIS.color")
    return graph


def measure(args):
    import numpy as np
    import time
    w = args.width
    args.output.mkdir(exist_ok=True,parents=True)
    app = f.Testbed(width=w,height=w,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    names = [k+"_"+v for k in args.kinds for v in args.modes]
    graph = make_graph(app.create_render_graph("KernelStudy"),names[0],args.seed,args.band,args.spacing)
    gp = graph.get_pass("GPIS")
    app.render_graph = graph
    app.load_scene(HERE/"Knot.pyscene")
    app.scene.camera.aspectRatio = 1.
    for i,name in enumerate(names):
        if i:
            gp.set_properties(dict(cloudLODFile=asset(name), seed=args.seed))
        if not gp.properties["sdfPrimaryNormals"] or gp.properties["cloudPairSpacing"]!=2:
            raise ValueError("Unexpected pass settings")
        # Store moments, never individual sample images. A miss contributes
        # zero to both the coverage and the premultiplied normal/depth maps.
        normal = np.zeros((w,w,3),np.float32)
        hit = np.zeros((w,w),np.float32)
        z = np.zeros_like(hit)
        zz = np.zeros_like(hit)
        early = np.zeros_like(hit)
        counts = []
        start = time.perf_counter()
        print("start", name, flush=True)
        for j in range(args.spp):
            app.frame()
            sample = graph.get_output("GPIS.color").to_numpy().reshape(w,w,4)
            t = sample[...,3]
            good = t>=0
            offset = np.where(good,7.5-t,0.)
            normal += sample[...,:3]
            hit += good
            z += offset
            zz += offset*offset
            early += good & (t<=7.5)
            counts.append(good.sum())
            if j==0 or (j+1)%128==0:
                print(name,j+1,round(float(good.mean()),6),round(time.perf_counter()-start,2),flush=True)
        if not (0 < hit.mean() < args.spp and np.isfinite(normal).all() and np.isfinite(zz).all()
                and np.ptp(counts)>0 and np.all(np.linalg.norm(normal,axis=2)<=hit+.005)):
            raise RuntimeError(f"Check depth/normal output for {name}")
        np.savez_compressed(args.output/(name+".npz"),hit=hit/args.spp,normal=normal/args.spp,
                            early=early/args.spp,z=z/args.spp,zz=zz/args.spp,
                            frame_counts=counts,spp=args.spp,width=w,band=args.band,seed=args.seed,spacing=args.spacing)
        print("finished",name,round(float(hit.mean()/args.spp),7),flush=True)


if "m" in globals():
    graph = make_graph(f.RenderGraph("KernelStudy"),os.getenv("FALCOR_KERNEL","medium_w90"),SEED,3.)
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(HERE/"Knot.pyscene"))
elif __name__=="__main__":
    import argparse
    kernels = json.loads((ROOT/"fields/kernels.json").read_text(encoding="utf8"))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width",type=int,default=384)
    p.add_argument("--spp",type=int,default=256)
    p.add_argument("--band",type=float,default=3.)
    p.add_argument("--spacing",type=float,default=.5,help="Relative lattice interval, .25 for the convergence test")
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--kinds",nargs="+",choices=("medium","surface"),default=["medium","surface"])
    p.add_argument("--modes",nargs="+",choices=list(kernels),default=list(kernels))
    p.add_argument("--output",type=Path,default=ROOT)
    args=p.parse_args()
    if args.width<32 or args.spp<2 or not 0.<=args.band<float("inf"):
        p.error("Use width >=32, spp >=2 and a finite, nonnegative band")
    measure(args)
