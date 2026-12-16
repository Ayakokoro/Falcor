"""Compare the same GP assets in expectation, independent of the performance capture.

One measurement block contains 'spp/blocks' successive frames. Use disjoint
blocks for products so a different random-number mapping is not counted as bias.
"""
import argparse
import json
import time
import numpy as np

from Benchmark import METHODS, SCENES, Y, make_pass
from Fields import HERE, OUT, ROOT, SEED, falcor
from Render import png, srgb


def measure(delta, ref):
    """Cross-block estimate of the squared difference between expected images."""
    def power(data):
        n = len(data)
        total = data.sum(axis=0)
        return float(np.mean(total**2-(data**2).sum(axis=0))/(n*(n-1)))
    d = power(delta)
    r = power(ref)
    mean = np.mean(delta,axis=(1,2))
    n = len(delta)
    # Delete-one jackknife; uncertainty is on the squared quantity.
    sub = np.array([power(np.delete(delta, i, axis=0)) for i in range(n)])
    return dict(mse=d, mse_se=float(np.std(sub)*np.sqrt(n-1)), ref_power=r,
                rms=float(np.sqrt(max(0.,d))), rel_rms=float(np.sqrt(max(0.,d)/r)) if r>0 else None,
                raw_rms=float(np.sqrt(np.mean(delta.mean(axis=0)**2))),
                raw_mae=float(np.mean(abs(delta.mean(axis=0)))),
                bias=float(mean.mean()), bias_se=float(np.std(mean,ddof=1)/np.sqrt(n)),
                reference_mean=float(ref.mean()), mean=float((ref+delta).mean()))


def analyze(folder, stages, methods):
    results = {}
    for stage in stages:
        ref = None
        rows = {}
        for method in methods:
            tag = f"{stage}-{method}"
            with np.load(folder/(tag+".npz")) as data:
                means = data["blocks"].astype(float)
                spp = int(data["spp"])
            avg = means.mean(axis=0)
            if stage=="primary":
                if avg.min() < -1.e-4 or avg.max() > 1.0001:
                    raise ValueError("Transmission outside [0,1]")
                disp = np.repeat(srgb(avg)[...,None],3,axis=2)
            else:
                disp = srgb(avg/(1.+avg))
                means = means @ Y
            png(disp,folder/(tag+".png"))
            if ref is None:
                ref = means
            if means.shape!=ref.shape or not np.isfinite(means).all():
                raise ValueError("Mismatched or invalid asset output")
            row = measure(means-ref,ref)
            row.update(spp=spp, blocks=len(means), width=avg.shape[1], height=avg.shape[0])
            rows[method] = row
            print(folder.name,stage,method,"rms",row["rms"],"rel_rms",row["rel_rms"],"bias",row["bias"],flush=True)
        results[stage] = rows
    (folder/"stats.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


def render(args, folder, methods):
    f = falcor()
    s = args.scene
    w, h = args.width, round(args.width/(1. if s=="Iris" else SCENES[s][0]))
    app = f.Testbed(width=w,height=h,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE/"Iris.pyscene" if s=="Iris" else ROOT/"Scene"/s/(s+".pyscene"))
    app.scene.camera.aspectRatio = w/h
    if s=="Iris":
        app.scene.camera.frameHeight = 36.
        app.scene.camera.focalLength = 92.
    for family in ("lattice","macro"):
        todo = [(stage,m) for stage in args.stages for m in methods
                if m.startswith("macro")== (family=="macro")]
        if not todo:
            continue
        graph, gp = make_pass(app, f, s, family, accumulate=True)
        for stage, method in todo:
            file = folder/(stage+"-"+method+".npz")
            if (args.resume or (args.refresh_macro and family=="lattice")) and file.is_file():
                with np.load(file) as data:
                    if (int(data["spp"])==args.spp and data["blocks"].shape[:3]==(args.blocks,h,w)
                            and int(data["seed"])==args.seed):
                        continue
            primary = stage=="primary"
            opts = dict(sdfGroundEnabled=not primary,sdfPrimaryAlbedo=primary,
                        sdfPrimaryDistance=False,sdfDirectOnly=False,seed=args.seed)
            if family=="macro":
                opts.update(tracking="delta" if method=="macro-delta" else "integral")
            else:
                opts.update(latticeKnotSubdivisions={"fast":1,"precise":2}.get(method,0),
                            latticeMode=2 if method=="two" else 0)
            gp.set_properties(opts)
            if any(gp.properties[k]!=v for k,v in opts.items()):
                raise RuntimeError("Inconsistent rendering settings")
            blocks = []
            start = time.perf_counter()
            prev = 0.
            for block in range(1,args.blocks+1):
                for _ in range(args.spp//args.blocks):
                    app.frame()
                rgba = graph.get_output("Mean.output").to_numpy().reshape(h,w,4)
                mean = 1.-rgba[...,3] if primary else rgba[...,:3]
                total = mean.astype(float)*block
                image = (total-prev).astype("f4")
                if not np.isfinite(image).all() or image.min() < -.0002 or image.max()<=0. or (primary and image.max()>1.0002):
                    raise RuntimeError(f"Bad block {stage} {method} {block} {image.min()} {image.max()}")
                if blocks and np.array_equal(blocks[-1], image):
                    raise RuntimeError("Frozen sample stream")
                prev = total
                blocks.append(image)
                if block in (1,args.blocks):
                    print(s,stage,method,block,"mean",image.mean(dtype=float),"s",round(time.perf_counter()-start,2),flush=True)
            np.savez_compressed(file,blocks=np.stack(blocks),seed=args.seed,spp=args.spp)
        del gp,graph


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=["Iris",*SCENES],required=True)
    p.add_argument("--width",type=int,default=512)
    p.add_argument("--spp",type=int,default=512)
    p.add_argument("--blocks",type=int,default=8)
    p.add_argument("--stages",nargs="+",choices=["primary","beauty"],default=["primary","beauty"])
    p.add_argument("--methods",nargs="+",choices=METHODS,default=["fast","two","macro-delta"])
    p.add_argument("--seed",type=int,default=SEED+1000000)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--refresh-macro",action="store_true",help="Reuse matching lattice captures and rerun both local trackers.")
    p.add_argument("--analyze",action="store_true")
    p.add_argument("--tag",default="assets")
    args=p.parse_args()
    if args.blocks<3 or args.spp<args.blocks or args.spp%args.blocks or args.width<2:
        p.error("At least three complete measurement blocks and valid dimensions are required")
    methods=list(dict.fromkeys(["lattice"]+args.methods))
    folder=OUT/args.tag/args.scene
    folder.mkdir(parents=True,exist_ok=True)
    if not args.analyze:
        render(args,folder,methods)
    analyze(folder,args.stages,methods)
