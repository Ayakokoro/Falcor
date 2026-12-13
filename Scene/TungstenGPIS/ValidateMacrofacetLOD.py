"""Paired Dragon LOD study. Run in the Release Falcor Python environment."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from ValidateMacrofacet import NAME, ROOT, SEED, REFERENCE_SEED, graph_for, measure


OUT = ROOT / "build/TungstenGPIS/macrofacet-lod" / NAME
ASSETS = ROOT / "build/TungstenGPIS/lod" / NAME
METHODS = ("project", "point", "variance", "gradient", "acf")
MODELS = ("ggx", "conductor", "lattice")


def cases(methods):
    source = ROOT / "Scene" / NAME / (NAME+".gpis")
    yield "L0", source
    yield "L0-noise", source
    for level in range(1,5):
        for method in methods:
            tag = f"L{level}-{method}"
            yield tag, ASSETS / (tag+".gpis")


def capture(args, model):
    import falcor as f

    w, h = args.width, args.width//2
    dest = args.output / "raw"
    dest.mkdir(exist_ok=True, parents=True)
    per_batch = args.spp//args.batches
    config = dict(model=model, width=w, height=h, spp=args.spp, batches=args.batches, frames=args.frames,
                  octree_sigma=3., max_bounces=20, rr_start=3, scene=NAME)
    if model == "lattice":
        config.update(lattice_mode=2, spacing_in_ell=.5)
    app = graph = gp = None
    for tag, path in cases(args.methods):
        key = model+"-"+tag
        dst = dest / (key+".npz")
        seed = REFERENCE_SEED if tag == "L0-noise" else SEED
        config.update(tag=tag, size=path.stat().st_size, mtime=path.stat().st_mtime_ns,
                      seed=seed, seeds=[seed+i*per_batch for i in range(args.batches)])
        if args.resume and dst.is_file():
            with np.load(dst) as old:
                if json.loads(str(old["config"])) == config:
                    print("Reusing",key,flush=True)
                    continue
        print("Starting", key, flush=True)
        start = time.perf_counter()
        if app is None:
            app = f.Testbed(width=w,height=h,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
            graph, gp = graph_for(app,model)
        # Setting sdfFile reloads the tables and rebuilds each level's sparse tree.
        if tag not in ("L0","L0-noise"):
            gp.set_properties({"sdfFile":str(path.resolve(strict=True))})
        props = gp.properties
        if (Path(props["sdfFile"]).resolve() != path.resolve() or not props["tabulatedOctree"] or
                props["tabulatedOctreeSigma"] != 3. or not props["sdfGroundEnabled"] or
                not props["sdfSunEnabled"] or not props["sdfUseSceneEnvMap"]):
            raise RuntimeError(f"Unexpected renderer settings at {key}")
        if model != "lattice" and props["phase"] != model:
            raise RuntimeError(f"Unexpected phase for {key}")
        if model == "lattice" and (props["latticeMode"] != 2 or props["latticeSpacingInEll"] != .5):
            raise RuntimeError(f"Unexpected lattice settings for {key}")
        ms = measure(app,gp,args.frames)
        chunks = np.empty((args.batches,h,w,4),dtype=np.float32)
        for i,seed in enumerate(config["seeds"]):
            gp.set_properties({"seed":seed})
            for _ in range(per_batch):
                app.frame()
            chunks[i,...,:3] = graph.get_output("Color.output").to_numpy().reshape(h,w,4)[...,:3]
            chunks[i,...,3] = graph.get_output("Mask.output").to_numpy().reshape(h,w,4)[...,0]
        cov = chunks[...,3]
        if (not np.isfinite(chunks).all() or not .05 < cov.mean() < .55 or cov.min() < 0
                or cov.max() > 1 or chunks[...,:3].max() <= 0 or np.array_equal(cov[0],cov[-1])):
            raise ValueError(f"Invalid or repeated batch for {key}")
        if not np.allclose(cov*per_batch,np.rint(cov*per_batch),atol=1.e-4,rtol=0):
            raise ValueError(f"Accumulation did not reset at {key}")
        if model == "conductor":
            other = dest/f"ggx-{tag}.npz"
            if other.is_file():
                with np.load(other) as prev:
                    check = json.loads(str(prev["config"]))
                    if check == dict(config,model="ggx"):
                        np.testing.assert_array_equal(cov,prev["batches"][...,3])
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp,config=json.dumps(config),ms=ms,batches=chunks)
        tmp.replace(dst)
        print(f"{key} {ms:.3f} ms, coverage {cov.mean():.6f}, {time.perf_counter()-start:.1f}s",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    parser.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    parser.add_argument("--width",type=int,default=256)
    parser.add_argument("--spp",type=int,default=512)
    parser.add_argument("--batches",type=int,default=8)
    parser.add_argument("--frames",type=int,default=8)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if (args.width < 16 or args.width%2 or args.batches < 3 or args.spp < args.batches or
            args.spp > REFERENCE_SEED-SEED or
            args.spp%args.batches or args.frames < 2):
        parser.error("Expected even width >= 16, >= 3 equal batches, <= 1M spp and >= 2 timing frames.")
    for model in args.models:
        capture(args,model)


if __name__ == "__main__":
    main()
