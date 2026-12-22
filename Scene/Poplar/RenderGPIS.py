"""Mogwai demo and headless comparison of the Poplar micro-CT volume."""
from pathlib import Path
import math
import falcor as f

HERE = Path(__file__).resolve().parent
SCENE = HERE / "Poplar.pyscene"
OUTPUT = HERE.parents[1] / "build/Poplar"
SEED = 37183
VIEWS = {"front": 0., "oblique": 30.}
METHODS = ("macro", "single", "dual")
# Additional files produced by LongRange/Fit.py. Keep the original default
# presets usable without any long-range fit on disk.
FIELD_METHODS = METHODS + ("fixed", "signed", "free", "positive", "mix0", "mix1", "mixdual0", "mixdual1")


def field(folder, method, n):
    if method not in FIELD_METHODS:
        raise ValueError(f"Use one of {FIELD_METHODS}")
    return str((folder/f"{method}-{n}.gpis").resolve(strict=True))


def view(camera, degrees):
    theta = math.radians(degrees)
    camera.position = f.float3(4*math.sin(theta), 0., 4*math.cos(theta))
    camera.target = f.float3(0.)
    camera.up = f.float3(0., 1., 0.)
    camera.aspectRatio = 1.
    camera.frameHeight = 24.
    camera.focalLength = 72.


def setup(g, method, n, folder=HERE, seed=SEED, viewer=False):
    macro = method == "macro"
    options = dict(sdfFile=field(folder, method, n), seed=seed,
                   jointMaterialMode=0, jointClipToBounds=True,
                   sdfFixedAlbedo=f.float3(.65, .46, .26),
                   sdfGroundEnabled=False, sdfSunEnabled=True,
                   sdfSunDirection=f.float3(-.45, .6, 1.), sdfSunIrradiance=f.float3(4.),
                   sdfSunSkyScale=0., sdfDirectOnly=False, useRussianRoulette=True,
                   russianRouletteStartBounce=1, tabulatedOctree=True,
                   tabulatedOctreeSigma=3., tabulatedOctreeLeafSize=1)
    if macro:
        options.update(tracking="fixed", phase="lambert", maxBounces=20)
    else:
        options.update(jointRaySpacing=True, sdfBSDF="lambert",
                       latticeSpacingInEll=.5, kernelRadiusInEll=3.)
    gp = g.create_pass("GPIS", "MacrofacetGPISPass" if macro else "LatticeGPISPass", options)
    acc = None
    if viewer:
        acc = g.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
        g.add_edge("GPIS.color", "Accumulate.input")
        g.mark_output("Accumulate.output")
    else:
        g.mark_output("GPIS.color")
    return gp, acc


def measure(args):
    import numpy as np
    import time
    w = args.width
    args.output.mkdir(exist_ok=True, parents=True)
    app = f.Testbed(width=w, height=w, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    # A single lattice graph loads both single and dual parameters.
    for macro in (True, False):
        modes = [k for k in args.methods if (k == 'macro') == macro]
        if not modes:
            continue
        graph = app.create_render_graph("Poplar " + modes[0])
        gp, _ = setup(graph, modes[0], args.levels[0], args.folder, args.seed)
        app.render_graph = graph
        def sample():
            app.frame()
            values = graph.get_output('GPIS.color').to_numpy().reshape(w, w, 4)
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite GPU sample')
            return values

        for method in modes:
            for n in args.levels:
                asset = field(args.folder, method, n)
                gp.set_properties(dict(sdfFile=asset, seed=args.seed))
                props = gp.properties
                if not props["jointClipToBounds"] or (macro and props['tracking'] != 'fixed'):
                    raise ValueError("Incorrect clip or tracking settings")
                for name in args.views:
                    output = args.output/f"{method}-{n}-{name}.npz"
                    view(app.scene.camera, VIEWS[name])
                    hit = np.zeros((w, w), float)
                    normal = np.zeros((w, w, 3), float)
                    distance = np.zeros_like(hit)
                    light = np.zeros_like(normal)
                    print('Rendering', output.stem, flush=True)
                    primary_only = getattr(args, "primary_only", False)
                    for diagnostic in ((True,) if primary_only else (True, False)):
                        gp.set_properties(dict(seed=args.seed, sdfPrimaryNormals=diagnostic))
                        sample()  # compile and capture any camera / graph changes before averaging
                        gp.set_properties(dict(seed=args.seed))
                        start = time.perf_counter()
                        for _ in range(args.spp):
                            values = sample()
                            rgb, t = values[:, :, :3], values[:, :, 3]
                            if diagnostic:
                                valid = t >= 0.
                                if not ((valid | (t == -1.)).all() and
                                        (np.abs(np.sum(rgb*rgb, axis=2)-valid.astype(float)) < 1.e-4).all()):
                                    raise ValueError('Expected unit normals and a distance or the miss sentinel')
                                hit += valid
                                normal += rgb
                                distance += np.maximum(t, 0.)
                            else:
                                light += rgb
                        print('geometry' if diagnostic else 'lighting', args.spp,
                              round(time.perf_counter()-start, 3), 's incl. readback', flush=True)
                    arrays = dict(hit=hit, normal=normal, depth=distance, radiance=light)
                    if hit.max()==0. or (not primary_only and (light.max()<=0. or light.min()<0.)):
                        raise ValueError("Expected illuminated wood")
                    if primary_only:
                        del arrays['radiance']
                    print('means', hit.mean()/args.spp, light.mean()/args.spp, flush=True)
                    np.savez_compressed(output, width=w, spp=args.spp, seed=args.seed,
                                        **{k:(v/args.spp).astype('f') for k,v in arrays.items()})


if 'm' in globals():
    m.resizeFrameBuffer(512, 512)
    poplar_graphs = {}
    for method in METHODS:
        g = f.RenderGraph('Poplar / ' + method)
        poplar_graphs[method] = (g, *setup(g, method, 32, viewer=True))
        m.addGraph(g)
    m.setActiveGraph(poplar_graphs['dual'][0])
    m.loadScene(str(SCENE))

    def poplar_show(method):
        """Select 'macro', 'single' or 'dual'."""
        g, _, acc = poplar_graphs[method]
        m.setActiveGraph(g)
        acc.reset()

    def poplar_view(angle):
        view(m.scene.camera, angle)
        for _, _, acc in poplar_graphs.values():
            acc.reset()

    def poplar_lod(n):
        files = {k:field(HERE, k, n) for k in METHODS}
        for k, (_, gp, acc) in poplar_graphs.items():
            gp.set_properties(dict(sdfFile=files[k], seed=SEED))
            acc.reset()

    def poplar_lighting(enabled=True):
        """False shows a coverage mask in white; its complement is transmission."""
        color = f.float3(.65, .46, .26) if enabled else f.float3(1.)
        for _, gp, acc in poplar_graphs.values():
            gp.set_properties(dict(sdfPrimaryAlbedo=not enabled, sdfFixedAlbedo=color, seed=SEED))
            acc.reset()

elif __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width', type=int, default=160)
    p.add_argument('--spp', type=int, default=128)
    p.add_argument('--levels', nargs='+', type=int, default=[32,16,8])
    p.add_argument('--views', nargs='+', choices=VIEWS, default=list(VIEWS))
    p.add_argument('--methods', nargs='+', choices=FIELD_METHODS, default=METHODS)
    p.add_argument('--primary-only', action='store_true', help='Store first-hit statistics only, without lighting')
    p.add_argument('--folder', type=Path, default=HERE)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--seed', type=int, default=SEED)
    args = p.parse_args()
    if args.width < 4 or args.spp < 1:
        p.error('Expected width >= 4 and spp >= 1')
    measure(args)
