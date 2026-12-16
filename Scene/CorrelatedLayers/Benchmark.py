"""End-to-end D3D12 pass timings, with hit and radiance controls at common seeds."""
import argparse
import json
from runpy import run_path

import numpy as np

from Fields import ROOT, OUT, HERE, SEED, falcor, renderer
from Render import iris, options
from ValidateOctree import SCENES


METHODS = ("lattice", "fast", "precise", "two", "macro", "macro-delta")
Y = np.array([.2126, .7152, .0722])


def configure(gp, method, stage, seed=SEED):
    primary = stage == "primary"
    state = dict(seed=seed, sdfGroundEnabled=not primary, sdfPrimaryAlbedo=primary, sdfPrimaryDistance=primary,
                 sdfDirectOnly=stage == "direct")
    if method.startswith("macro"):
        state.update(tracking="delta" if method == "macro-delta" else "integral")
    else:
        state.update(latticeMode=2 if method == "two" else 0,
                     latticeKnotSubdivisions={"fast":1, "precise":2}.get(method, 0))
    gp.set_properties(state)
    props = gp.properties
    if any(props.get(k) != v for k, v in state.items()):
        raise RuntimeError(f"Render settings mismatch for {method} {stage}")


def make_pass(app, f, name, family, accumulate=False):
    if name=="Iris":
        return renderer(app, f, iris(), family, options(f, "beauty"), accumulate=accumulate)
    folder = ROOT / "Scene" / name
    _, sun, rgb, ground, size = SCENES[name]
    config = run_path(str(folder / "RenderGPIS.py"))
    opts = dict(sdfGroundEnabled=True, sdfUseSceneEnvMap=True, sdfSunDirection=f.float3(*sun),
                sdfSunIrradiance=f.float3(*rgb), sdfGroundAlbedo=f.float3(*ground),
                sdfSunSkyScale=1., sdfGroundHalfExtent=size, tabulatedOctree=True, tabulatedOctreeSigma=3.)
    if family == "macro":
        opts.update(phase="ggx", maxBounces=20)
    else:
        opts.update(sdfBSDF="ggx", latticeBaseEll=config["LATTICE_BASE_ELL"], latticePairCapacity=config["PAIR_CAPACITY"])
    return renderer(app, f, folder / (name + ".gpis"), family, opts, accumulate=accumulate)


def time_block(app, frames):
    # First sample sets up Falcor's per-event recording buffers.
    p = app.profiler
    p.enabled, p.paused = True, False
    for _ in range(5):
        app.frame()
    p.start_capture(frames+1)
    for _ in range(frames+1):
        app.frame()
    events = p.end_capture()["events"]
    p.enabled = False
    records = next(v["records"] for k, v in events.items() if k.endswith("/GPIS/gpu_time"))
    if len(records) != frames or not np.isfinite(records).all() or min(records) <= 0:
        raise RuntimeError(f"Invalid GPU times {records}")
    return list(map(float, records))


def stats(val, ref, primary):
    if not np.isfinite(val).all():
        raise ValueError("Nonfinite capture")
    diff = np.abs(val - ref)
    result = dict(changed_fraction=float(np.any(diff!=0, axis=-1).mean()), max_abs=float(diff.max()))
    if primary:
        a, b = val[..., 3], ref[..., 3]
        mask, hit = a>=0, b>=0
        common = mask & hit
        if not common.any() or mask.all():
            raise ValueError("Unexpected mask")
        result.update(coverage=float(mask.mean()), mask_diff=float((mask!=hit).mean()),
                      mask_diff_per_union=float((mask!=hit).sum()/(mask|hit).sum()),
                      depth_mae=float(np.mean(np.abs(a[common]-b[common]))),
                      depth_p99=float(np.quantile(np.abs(a[common]-b[common]), .99)))
    else:
        y, yr = val[..., :3] @ Y, ref[..., :3] @ Y
        delta = (y-yr).mean(axis=(1, 2))
        result.update(luma=float(y.mean()), delta_y=float(delta.mean()),
                      delta_se=float(delta.std(ddof=1)/np.sqrt(len(delta))),
                      paired_y_mae=float(np.mean(np.abs(y-yr))))
    return result


def run(args):
    f = falcor()
    h, w = round(args.width / (1. if args.scene=="Iris" else SCENES[args.scene][0])), args.width
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    scene = HERE/"Iris.pyscene" if args.scene=="Iris" else ROOT/"Scene"/args.scene/(args.scene+".pyscene")
    app.load_scene(scene)
    app.scene.camera.aspectRatio = w/h
    if args.scene == "Iris":
        app.scene.camera.frameHeight = 36.
        app.scene.camera.focalLength = 92.
    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    report = dict(scene=args.scene, seed=SEED, width=w, height=h, samples=args.samples, frames=args.frames,
                  rounds=args.rounds, methods=args.methods, results={s:{} for s in args.stages})
    methods = list(dict.fromkeys(["lattice"]+args.methods))
    passes = {"lattice": make_pass(app, f, args.scene, "lattice")}
    if any(m.startswith("macro") for m in methods):
        passes["macro"] = make_pass(app, f, args.scene, "macro")
    for stage in args.stages:
        active = methods
        ref = None
        for index in range(args.rounds):
            for method in (active if index%2==0 else active[::-1]):
                graph, gp = passes["macro" if method.startswith("macro") else "lattice"]
                if app.render_graph != graph:
                    app.render_graph = graph
                configure(gp, method, stage, SEED+index*5000)
                ms = time_block(app, args.frames)
                row = report["results"][stage].setdefault(method, dict(ms=[]))
                row["ms"].append(ms)
                row["median"] = float(np.median(row["ms"]))
                if not index:
                    configure(gp, method, stage)
                    images = np.empty((args.samples, h, w, 4), dtype=np.float32)
                    for image in images:
                        app.frame()
                        image[:] = graph.get_output("GPIS.color").to_numpy().reshape(h,w,4)
                    if method=="lattice":
                        ref = images
                    row.update(stats(images, ref, stage=="primary"))
                    del images
                row["speedup"] = report["results"][stage]["lattice"]["median"]/row["median"]
                print(args.scene, index, stage, method, "ms", round(float(np.median(ms)),4),
                      "paired", row.get("mask_diff", row.get("delta_y")), flush=True)
        for method, row in report["results"][stage].items():
            row["speedup"] = report["results"][stage]["lattice"]["median"]/row["median"]
        (out / f"{args.scene}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--stages", nargs="+", default=["primary", "beauty"], choices=("primary","direct","beauty"))
    p.add_argument("--scene", default="Iris", choices=(*SCENES, "Iris"))
    p.add_argument("--tag", default="release")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = p.parse_args()
    if min(args.width, args.rounds, args.frames) < 1 or args.samples < 2:
        p.error("Use positive dimensions and at least two paired samples.")
    run(args)
