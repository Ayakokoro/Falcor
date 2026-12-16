"""Matched timing and pixel checks for eliminating shadow-ray root refinement."""
import argparse
import json
import numpy as np

from Benchmark import make_pass, configure, time_block, SCENES
from Fields import HERE, ROOT, OUT, SEED, falcor


def measure(args):
    f = falcor()
    scene = args.scene
    h, w = round(args.width / (1. if scene == "Iris" else SCENES[scene][0])), args.width
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE/"Iris.pyscene" if scene == "Iris" else ROOT/"Scene"/scene/(scene+".pyscene"))
    app.scene.camera.aspectRatio = w/h
    if scene == "Iris":
        app.scene.camera.frameHeight = 36.
        app.scene.camera.focalLength = 92.
    graph, gp = make_pass(app, f, scene, "lattice")
    folder = OUT / "occlusion"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for stage in args.stages:
        for method in args.methods:
            timings = [[], []]
            paired = []
            def select(any_hit, seed):
                configure(gp, method, stage, seed)
                gp.set_properties(dict(sdfShadowAnyHit=bool(any_hit)))
                if gp.properties["sdfShadowAnyHit"] != bool(any_hit):
                    raise RuntimeError("Any-hit setting did not update")
            for i in range(args.rounds):
                # Interleave the two shader variants in ABBA order.
                for any_hit in ((0,1) if i%2 == 0 else (1,0)):
                    select(any_hit, SEED+3000*i)
                    ms = time_block(app, args.frames)
                    timings[any_hit].append(ms)
                    print(scene, stage, method, i, any_hit, np.median(ms), flush=True)
            for any_hit in (0,1):
                select(any_hit, SEED+2000000)
                images = np.empty((args.samples,h,w,4), dtype=np.float32)
                for image in images:
                    app.frame()
                    image[:] = graph.get_output("GPIS.color").to_numpy().reshape(h,w,4)
                if not np.isfinite(images).all() or not images[...,:3].max() > 0.:
                    raise ValueError("Invalid color capture")
                paired.append(images)
            diff = abs(paired[1] - paired[0])
            a, b = map(float, np.median(timings, axis=(1,2)))
            record = dict(scene=scene, width=w, height=h, stage=stage, method=method, ms=timings,
                          full=a, any=b, speedup=a/b, samples=args.samples, compared=args.samples*h*w,
                          changed=int(np.count_nonzero(np.any(diff!=0.,axis=-1))),
                          max_abs=float(diff.max()), mae=float(diff.mean()))
            print("Speedup",a/b,"changed",record["changed"],"of",record["compared"],
                  "max |d|",record["max_abs"],flush=True)
            rows.append(record)
            (folder/(scene+".json")).write_text(json.dumps(rows, indent=2, allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",required=True,choices=(*SCENES,"Iris"))
    p.add_argument("--stages",nargs="+",default=["direct","beauty"],choices=["direct","beauty"])
    p.add_argument("--methods",nargs="+",default=["lattice","fast"],choices=["lattice","fast","two","precise"])
    p.add_argument("--width",type=int,default=512)
    p.add_argument("--frames",type=int,default=16)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--samples",type=int,default=8)
    args=p.parse_args()
    if min(args.width,args.frames,args.rounds,args.samples)<1:
        p.error("All counts must be positive")
    measure(args)
