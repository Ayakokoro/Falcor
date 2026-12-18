"""Open in Mogwai, or capture pure-cloud first-flight and lighting diagnostics."""
from pathlib import Path
from runpy import run_path
import falcor as f

SCENE = Path(__file__).resolve().parent
ROOT = SCENE.parents[1]
OUT = ROOT / "build/sunrise/spatial-pair"
PRIMARY_SEED = 27409123
LIGHT_SEED = 6991734
SPACING = {"shared": 0, "separate": 1, "cached": 2}


def cloud_graph(path, graph=None, band=3., primary=False, spacing="cached"):
    factory = run_path(str(ROOT/"scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    return factory(graph=graph, cloudLODFile=str(path.resolve(strict=True)),
                   seed=PRIMARY_SEED, cloudColor=f.float3(.94,.955,.995),
                   sdfSunDirection=f.float3(.158,.141,-1.), sdfSunIrradiance=f.float3(12.,5.4,2.),
                   sdfSunSkyScale=.38, sdfSunEnabled=True, sunriseSky=True,
                   latticeSpacingInEll=.5, cloudPairSpacing=SPACING[spacing], fieldBandSigma=band, sdfPrimaryNormals=primary,
                   useRussianRoulette=True, russianRouletteStartBounce=3)


def measure(args):
    import json
    import time
    import numpy as np
    from RenderSunrise import sunrise_graph, write_png

    pt = args.mode == "pt"
    samples = args.samples or (1024 if pt else 256)
    dest = (args.output or args.folder) / (args.tag or args.mode)
    dest.mkdir(parents=True,exist_ok=True)
    w,h = args.width, args.width*9//16
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("SpatialCloud")
    if pt:
        graph = sunrise_graph(graph=graph, reference=True, opacity_only=True, seed=50318217,
                              cloud=args.cloud or ROOT/"build/sunrise/SunriseClouds.vdb")
    else:
        graph = cloud_graph(args.folder/(args.mode+".cloudpair"),graph,args.band,True,args.spacing)
    gp = graph.get_pass("GPIS")
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE/"Sunrise.pyscene")
    app.scene.camera.aspectRatio = w/h

    def frame():
        app.frame()
        rgba = graph.get_output("GPIS.color").to_numpy().reshape(h,w,4)
        if not np.isfinite(rgba).all():
            raise RuntimeError("Non-finite Falcor output")
        return rgba

    def capture(n, name):
        depth = np.empty((n,h,w),dtype=np.float32)
        time_per_frame=[]
        for j in range(n):
            t=time.perf_counter()
            depth[j] = frame()[:,:,3]
            time_per_frame.append(1e3*(time.perf_counter()-t))
            if j==0 or (j+1)%64==0:
                print(args.mode,name,j+1,'hit',float((depth[j]>=0.).mean()),flush=True)
        hit = depth>=0.
        if not (0.<hit.mean()<1.) or (depth[~hit]!=-1.).any() or np.array_equal(depth[0],depth[-1]):
            raise RuntimeError("Check first-hit output and seed sequence")
        np.save(dest/name,depth)
        return float(np.median(time_per_frame[min(4,n//2):]))

    if pt:
        capture(64,"pilot")
    times = dict(primary_ms=capture(samples,"depth"),width=w,height=h,samples=samples)
    if not pt:
        if gp.properties["cloudPairSpacing"] != SPACING[args.spacing]:
            raise RuntimeError("Cloud lattice configuration did not propagate to the pass")
        times.update(band=args.band,spacing_ratio=gp.properties["latticeSpacingInEll"],
                     spacing=args.spacing, asset=args.mode)
    if not pt and args.batches:
        gp.set_properties(dict(sdfPrimaryNormals=False,seed=LIGHT_SEED))
        rgb = np.zeros((args.batches,h,w,3),dtype=np.float64)
        dt=[]
        for j,batch in enumerate(rgb):
            for _ in range(8):
                t=time.perf_counter()
                batch += frame()[:,:,:3]
                dt.append(1e3*(time.perf_counter()-t))
            if j==0 or (j+1)%4==0:
                print(args.mode,"lighting",8*(j+1),flush=True)
        rgb /= 8.
        if rgb.max()<=0.:
            raise RuntimeError("Empty radiance")
        np.save(dest/"rgb",rgb.astype(np.float32))
        times.update(lit_ms=float(np.median(dt[4:])),lit_spp=8*args.batches)
        pixels = graph.get_output("Filmic.dst").to_numpy().reshape(h,w,4)
        write_png(dest/"lighting.png",pixels)
    print(args.mode,times,flush=True)
    (dest/"timings.json").write_text(json.dumps(times,indent=2),encoding="utf8")


if "m" in globals():
    import os
    default = "pair_joint" if (OUT/"pair_joint.cloudpair").is_file() else "pair"
    graph = cloud_graph(OUT/(os.getenv("FALCOR_CLOUD_PAIR",default)+".cloudpair"),
                        spacing=os.getenv("FALCOR_CLOUD_SPACING","cached"))
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE/"Sunrise.pyscene"))
elif __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",help="pt for the original VDB, or a file stem such as single, constant, pair")
    p.add_argument("--width",type=int,default=192)
    p.add_argument("--samples",type=int)
    p.add_argument("--batches",type=int,default=8,help="Eight-sample lighting batches, 0 disables lighting")
    p.add_argument("--band",type=float,default=3.)
    p.add_argument("--folder",type=Path,default=OUT)
    p.add_argument("--output",type=Path)
    p.add_argument("--tag",help="Subfolder for this capture, defaults to the asset stem")
    p.add_argument("--spacing",choices=SPACING,default="cached",help="Long-kernel lattice and interpolation policy")
    p.add_argument("--cloud",type=Path,help="VDB reference, only for pt")
    opts=p.parse_args()
    if opts.width<16 or opts.width%16 or (opts.samples is not None and opts.samples<2) or opts.batches<0:
        p.error("Use a width divisible by 16, at least two primary samples and nonnegative batches.")
    if not 0<=opts.band<float('inf') or not opts.mode.isidentifier() or (opts.tag is not None and not opts.tag.isidentifier()):
        p.error("Expected a valid mode name and nonnegative finite band.")
    measure(opts)
