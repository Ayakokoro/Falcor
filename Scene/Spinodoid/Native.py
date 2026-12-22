"""Offscreen D3D12 captures. Each sample is a black-wall or clear-sky event."""

import argparse
import time
import numpy as np
from RenderGPIS import f, RESULTS, SCENE, METHODS, LEVELS, SEED, field, setup, view, lighting, RANGE, SPAN


def run(args):
    out = RESULTS / args.out
    out.mkdir(exist_ok=True, parents=True)
    w = args.width
    app = f.Testbed(width=w, height=w, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    for macro in (True, False):
        methods = [k for k in args.methods if (k == "macro") == macro]
        if not methods:
            continue
        g = app.create_render_graph("Spinodoid / " + methods[0])
        gp, _ = setup(g, macro)
        app.render_graph = g
        for level in args.levels:
            for t in args.depths:
                for method in methods:
                    asset = field(method, level, t)
                    gp.set_properties(dict(sdfFile=asset, seed=args.seed, **lighting(args.reflect)))
                    opts = gp.properties
                    assert opts["jointClipToBounds"] and opts["tabulatedOctreeSigma"] == 3.0
                    assert opts["sdfUseSceneEnvMap"]
                    if macro:
                        assert opts["tracking"] == "fixed"
                    else:
                        assert opts["jointRaySpacing"] and opts["latticeSpacingInEll"] == 0.5
                    for angle in args.angles:
                        tag = f"{method}-{level}-{angle}-{t}"
                        path = out / (tag + ".npz")
                        if args.resume and path.exists():
                            with np.load(path) as src:
                                if (
                                    int(src["spp"]) == args.spp
                                    and int(src["width"]) == w
                                    and bool(src["reflect"]) == args.reflect
                                    and int(src["seed"]) == args.seed
                                ):
                                    continue
                        print("start", tag, flush=True)
                        view(app.scene.camera, angle)
                        app.frame()
                        gp.set_properties(dict(seed=args.seed))
                        start = time.perf_counter()
                        total = np.zeros((w, w, 3), np.float64)
                        for j in range(args.spp):
                            app.frame()
                            a = g.get_output("GPIS.color").to_numpy().reshape(w, w, 4)[..., :3]
                            if j == 0 and not args.reflect:
                                print("range", a.min(), a.max(), "corner", a[0, 0], flush=True)
                                if abs(a[0, 0, 0] - 1.0) > 0.002 or (np.abs(a - np.rint(a)) > 0.002).any():
                                    raise ValueError("Expected binary radiance on a unit white background")
                            total += a
                        elapsed = time.perf_counter() - start
                        image = (total / args.spp).astype("f")
                        if not np.isfinite(image).all() or image.min() < 0.0:
                            raise RuntimeError("Invalid rendered image")
                        if not args.reflect:
                            assert np.abs(image - image[..., :1]).max() < 0.0001 and image.max() <= 1.002
                            image = image[..., 0]
                        print(
                            tag,
                            "mean",
                            round(float(image.mean()), 5),
                            "seconds",
                            round(elapsed, 3),
                            flush=True,
                        )
                        np.savez_compressed(
                            path,
                            image=image,
                            width=w,
                            spp=args.spp,
                            seed=args.seed,
                            elapsed=elapsed,
                            angle=angle,
                            eighth=t,
                            span=SPAN,
                            range=RANGE,
                            method=method,
                            level=level,
                            reflect=args.reflect,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    p.add_argument("--angles", nargs="+", type=int, default=[0, 10, 20, 35])
    p.add_argument("--depths", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--out", default="native")
    p.add_argument("--reflect", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
