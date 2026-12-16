"""Measure the first-hit survival curve on two families of controlled .gpis objects."""
import argparse
import json
import time
import numpy as np

from Fields import BASE, COUNT, GAP, HERE, OUT, RATIOS, SEED, WIDTH, SUB, falcor, layers, ramp, renderer


def experiments(quick, n):
    for a in ((.5,) if quick else BASE):
        for q in ((.125, 4.) if quick else GAP):
            yield "stack", a, q, layers(a, q)
    for length in ((.25,) if quick else WIDTH):
        for ratio in ((1., 16.) if quick else RATIOS):
            yield "scale", length, ratio, ramp(length, ratio, n)


def run(args):
    f = falcor()
    s = args.size
    app = f.Testbed(width=s, height=s, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE / "Axial.pyscene")
    app.scene.camera.aspectRatio = 1.
    samples = s*s*args.frames
    cases = list(experiments(args.quick, args.sub))
    methods = args.methods
    fname = OUT / (args.tag + ".json")
    rows = []
    for idx, method in enumerate(methods):
        params = dict(sdfPrimaryAlbedo=True, sdfPrimaryDistance=True, sdfGroundEnabled=False)
        if method == "fine":
            params.update(latticeSpacingInEll=.25, latticePairCapacity=32)
        if method in ("fast", "precise"):
            params.update(latticeKnotSubdivisions=1 if method == "fast" else 2)
        if method == "macro-delta":
            params.update(tabulatedOctree=True, tabulatedOctreeSigma=6.)
        graph, gp = renderer(app, f, cases[0][3], method, params)
        if any(gp.properties.get(k) != v for k, v in params.items()):
            raise RuntimeError("Check the active renderer parameters")
        for i, (kind, a, q, path) in enumerate(cases):
            key = args.seed + i*10003
            gp.set_properties({"sdfFile": str(path), "seed": key})
            if gp.properties["seed"] != key or gp.properties["sdfFile"] != str(path):
                raise RuntimeError("Settings did not propagate.")
            start = time.perf_counter()
            frames = []
            prev = None
            for k in range(args.frames):
                app.frame()
                rgba = graph.get_output("GPIS.color").to_numpy().copy().reshape(-1, 4)
                dist = rgba[:, 3]
                if not np.isfinite(rgba).all() or not np.array_equal(dist >= 0., rgba[:, 0] > .5):
                    raise ValueError(f"Inconsistent primary AOV for {path}")
                if k and np.array_equal(dist, prev) and (dist >= 0).any():
                    raise RuntimeError("Repeated frame")
                prev = dist.copy()
                if kind == "stack":
                    if not np.all((dist == -1.) | ((dist >= .9999) & (dist <= 2*COUNT+1.001))):
                        raise RuntimeError("Hit outside the object")
                    # A ray passes m layers iff its first impact is after the m-th peak.
                    hits = dist[dist >= 0]
                    counts = np.bincount(np.clip(((hits-1.)*.5).astype(int), 0, COUNT-1), minlength=COUNT)
                    frames.append((s*s - counts.cumsum()).tolist())
                else:
                    if not np.all((dist == -1.) | ((dist >= .9999) & (dist <= 1.001+a*(1+2./args.sub)))):
                        raise RuntimeError("Hit outside the plateau")
                    frames.append([int((dist < 0).sum())])
            T = np.sum(frames, axis=0) / samples
            rows.append(dict(kind=kind, a=a, q=q, method=method, seed=key, size=s, samples=samples,
                             sub=args.sub, T=T.tolist(), transmitted=frames))
            print(f"{method:12s} {kind} {a:4g} {q:6g}  T1={T[0]:.6f}  Tlast={T[-1]:.6f}  {time.perf_counter()-start:.3f}s", flush=True)
        fname.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False), encoding="utf8")
    print(fname)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--sub", type=int, default=SUB)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--methods", nargs="+", default=["lattice", "macro", "fine", "two"],
                        choices=["lattice", "macro", "macro-delta", "fine", "two", "fast", "precise"])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--tag", default="sweep")
    args = parser.parse_args()
    if min(args.size, args.frames, args.sub) < 1:
        parser.error("Use positive resolutions and sample counts")
    run(args)
