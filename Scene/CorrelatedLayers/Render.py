"""Matched backlit and reflected-light renders of a stack of scalloped plates."""
import argparse
import sys
import time

import numpy as np
from Fields import OUT, ROOT, HERE, SEED, RENDER_METHODS, falcor, field, renderer

sys.path.insert(0, str(ROOT / "Scene/TungstenGPIS"))
from DenoiseReport import png


def iris(gap=.125, count=16, varying=False):
    # A continuous field. No resetting the stochastic realization at a plate.
    n = 140
    h = 1./n
    sigma = h/4.
    ell = 4*h/gap
    xy = np.arange(-n-6, n+7) * h
    name = f"Iris-{gap:g}"
    if varying:
        # Two octaves in log2(ell), with flat regions at both ends. The
        # middle node at x=0 lies exactly on the shared octave boundary.
        t = np.clip((xy + .6) / 1.2, 0., 1.)
        ell = (ell * np.exp2(2*t*t*(3.-2.*t)))[None, None, :]
        name = f"Iris-varying-{1./gap:g}-{4./gap:g}"
    x, y = np.meshgrid(xy, xy)
    r, theta = np.hypot(x, y), np.arctan2(y, x)
    nodes = np.full((4*count+1, len(xy), len(xy)), 8., np.float32)
    for j, s in enumerate(np.linspace(-1., 1., count)):
        twist = .065*s
        f = theta + .78 * r*r + twist
        petals = .5+.5*np.cos(12*f)
        outer = .964 + .036*np.cos(12*f) - .04*s*s
        # Running change of the trough in units of sigma. A narrow raised
        # rim and central ring keep their shape even in a mean-only view.
        trough = 1.37 - .85 * petals + .24 * np.cos(4*np.pi*r)
        groove = np.abs(r-.569-.108*np.cos(12*f+1.4))-.010
        ribs = (np.abs(np.sin(6*f))*r/6 - (.007+.012*petals))
        slots = np.sqrt(((r-.693)/.177)**2 + (np.cos(6*f+.05)/.43)**2) - 1.
        vents = np.sqrt(((r-.336)/.096)**2 + (np.sin(6*f)/.535)**2) - 1.
        rings = np.minimum(np.abs(r-.231)-.010, np.abs(r-.895)-.007)
        solid = np.minimum.reduce((ribs, rings, outer - .026-r))
        trough = np.minimum(trough, np.clip(92.*solid, -2.2, 8.))
        trough = np.minimum(trough, .40 + 65.*groove)
        holes = np.minimum(np.minimum(.085*slots, .076*vents), np.minimum(outer-r, r-.171))
        z = np.clip(np.maximum(trough, -105.*holes), -2.5, 8.)
        k = 2 + 4*j
        nodes[k] = z
        nodes[k-1] = nodes[k+1] = .5*(8.+z)
    return field(OUT / "fields" / f"{name}.gpis", sigma*nodes, sigma, ell, h,
                 (xy[0], 1.+xy[0], -2*count*h), (.83, .29, .065))


def srgb(x):
    x = np.clip(x, 0., 1.)
    return np.where(x < .0031308, 12.92*x, 1.055*x**(1./2.4)-.055)


def display(x, primary=False):
    if primary:
        return srgb(np.repeat((1.-x[..., 3])[..., None], 3, axis=2))
    return srgb(x[..., :3]/(1.+x[..., :3]))


def options(f, stage, tree=True):
    return dict(sdfPrimaryAlbedo=stage=="primary", sdfGroundEnabled=stage!="primary",
                sdfFixedAlbedo=f.float3(.91,.225,.044),
                sdfGroundHalfExtent=1000., sdfGroundAlbedo=f.float3(.075,.135,.19),
                sdfSunDirection=f.float3(-.63,.68,.6), sdfSunIrradiance=f.float3(7.5,7.1,6.9),
                sdfSunSkyScale=.30, sdfDirectOnly=stage=="direct", tabulatedOctree=tree)


def main(args):
    f = falcor()
    output = OUT / args.tag
    output.mkdir(parents=True, exist_ok=True)
    app = f.Testbed(width=args.size, height=args.size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE / "Iris.pyscene")
    app.scene.camera.aspectRatio = 1.
    app.scene.camera.frameHeight = 36.
    app.scene.camera.focalLength = 92.
    for gap in args.gaps:
        path = iris(gap)
        for stage in args.stages:
            for method in args.methods:
                settings = options(f, stage, not args.no_tree)
                graph, gp = renderer(app, f, path, method, settings, accumulate=True)
                tag = f"{stage}-{gap:g}-{method}"
                print("Begin", tag, flush=True)
                t0 = time.perf_counter()
                sums = []
                for sample in range(1, args.spp+1):
                    app.frame()
                    if sample in (args.spp//2, args.spp):
                        rgba = graph.get_output("Mean.output").to_numpy().copy().reshape(args.size, args.size, 4)
                        if not np.isfinite(rgba).all() or rgba[..., :3].max() <= 0.:
                            raise ValueError("Invalid render")
                        sums.append(rgba)
                        print(tag, sample, "mean", rgba.mean(axis=(0,1)), "seconds", time.perf_counter()-t0, flush=True)
                        png(display(rgba, stage=="primary"), output/(tag+".png"))
                np.savez_compressed(output / (tag+".npz"), rgba=sums[-1], half=sums[0], spp=args.spp,
                                    seed=SEED, gap=gap, octree=not args.no_tree, method=method, stage=stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="iris")
    p.add_argument("--methods", nargs="+", choices=RENDER_METHODS,
                   default=["lattice", "macro"])
    p.add_argument("--gaps", nargs="+", type=float, default=[.125])
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--spp", type=int, default=512)
    p.add_argument("--stages", nargs="+", choices=("primary","direct","beauty"), default=["primary","beauty"])
    p.add_argument("--no-tree", action="store_true")
    args = p.parse_args()
    if args.spp < 2 or args.spp % 2 or args.size < 1 or min(args.gaps) <= 0.:
        p.error("Expected a positive gap, image size and even spp")
    main(args)
