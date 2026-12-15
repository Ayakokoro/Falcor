"""Shared Mogwai and headless entry for the converted Tungsten GPIS scenes."""

import argparse
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[2]


def render(folder, mogwai, *, resolution, sun_direction, sun_irradiance, ground_albedo, ground_half_extent,
           pair_capacity=16, lattice_base_ell=(0., 0.), default_renderer=None):
    name = folder.name
    scene = folder / (name + ".pyscene")
    asset = folder / (name + ".gpis")
    # Keep the source aspect ratio. Frame size does not change the native volume.
    scale = min(1.0, 320 / max(resolution))
    preview_size = tuple(round(d * scale) for d in resolution)

    def setup(graph, primary=False, renderer="lattice", **traversal):
        if not asset.is_file():
            raise FileNotFoundError(f"Missing {asset}. Run python Scene/TungstenGPIS/Bake.py --scene {name} from the Falcor root.")
        make_graph = run_path(str(ROOT / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]
        if renderer == "lattice":
            traversal.setdefault("latticePairCapacity", pair_capacity)
            traversal.setdefault("latticeMode", 0)
            traversal.update(sdfBSDF="ggx", latticeBaseEll=lattice_base_ell, latticeSpacingInEll=.5,
                             kernelRadiusInEll=3., sdfSkyLighting=True)
        elif renderer != "macrofacet":
            raise ValueError("Expected renderer 'lattice' or 'macrofacet'.")
        pass_type = "MacrofacetGPISPass" if renderer == "macrofacet" else "LatticeGPISPass"
        # GPIS traces the fields from the binary. The .pyscene supplies the camera
        # and HDR environment. Approximate the local emitters by one distant key.
        return make_graph(
            graph=graph, renderer=pass_type, sdfFile=str(asset.resolve(strict=True)),
            sdfUseSceneEnvMap=True, sdfSunEnabled=True,
            sdfSunDirection=f.float3(*sun_direction), sdfSunIrradiance=f.float3(*sun_irradiance),
            sdfSunSkyScale=1.0, sdfGroundEnabled=not primary,
            sdfGroundAlbedo=f.float3(*ground_albedo), sdfGroundHalfExtent=ground_half_extent,
            useRussianRoulette=True, russianRouletteStartBounce=3, sdfPrimaryAlbedo=primary,
            **traversal,
        )

    if mogwai is not None:
        import os
        import falcor as f

        mogwai.resizeFrameBuffer(*preview_size)
        renderer = default_renderer or os.getenv("FALCOR_GPIS_RENDERER", "lattice")
        denoise = os.getenv("FALCOR_GPIS_DENOISE", "off") if renderer == "lattice" else "off"
        graph = setup(f.RenderGraph(name), renderer=renderer, denoise=denoise)
        mogwai.addGraph(graph)
        mogwai.setActiveGraph(graph)
        mogwai.loadScene(str(scene))

        def set_lattice_mode(mode):
            """Switch between single (0), Tungsten (1) and gradient variance matching (2)."""
            if renderer != "lattice":
                raise ValueError("Lattice mode is unavailable in the Macrofacet renderer.")
            if type(mode) is not int or mode not in (0, 1, 2):
                raise ValueError("Expected lattice mode 0, 1 or 2.")
            graph.get_pass("GPIS").set_properties({"latticeMode": mode})

        return set_lattice_mode

    parser = argparse.ArgumentParser(description=f"Render {name} with Lattice GPIS or an analytic macrofacet medium.")
    parser.add_argument("--renderer", choices=("lattice", "macrofacet"), default=default_renderer or "lattice")
    parser.add_argument("--phase", choices=("conductor", "ggx"), help="Macrofacet scattering. Defaults to ideal conductor.")
    parser.add_argument("--tracking", choices=("integral", "delta"),
                        help="Macrofacet free flights and shadows. Defaults to optical-depth integration.")
    parser.add_argument("--max-bounces", type=int, help="Macrofacet continuation limit. Defaults to 20.")
    parser.add_argument("--direct-only", action="store_true", help="Macrofacet direct sun diagnostic.")
    parser.add_argument("--width", type=int, help="Preview width. Defaults to 320 pixels on the longer side.")
    parser.add_argument("--height", type=int, help="Defaults to the width divided by the source aspect ratio.")
    parser.add_argument("--samples", type=int, default=32, help="Samples per pixel.")
    parser.add_argument("--primary", action="store_true", help="Show first-hit albedo and save linear coverage in alpha.")
    parser.add_argument("--denoise", choices=("off", "plain", "guided", "stat-depth", "stat-normal", "stat-specular"), default="off",
                        help="Filter HDR radiance before tone mapping and also save the unfiltered .raw.npy. Primary views bypass filtering.")
    parser.add_argument("--no-octree", action="store_true", help="Trace every cell without octree skipping.")
    parser.add_argument("--lattice-mode", type=int, choices=(0, 1, 2), default=0,
                        help="0 single lattice (default), 1 Tungsten blend, 2 gradient variance matching.")
    parser.add_argument("--pair-capacity", type=int, choices=(16, 32, 64), default=pair_capacity,
                        help="Gaussian pairs cached per ray in mode 0 (scene default %(default)s).")
    parser.add_argument("--octree-sigma", type=float, help="Statistical half-band for octree skipping in local sigma.")
    if name in ("ChessSet", "DragonGPIS"):
        parser.add_argument("--lod", type=int, choices=range(5), default=0, help="Baked GPIS level, 0 for the original field.")
        parser.add_argument("--lod-method", choices=("point", "project", "variance", "gradient", "acf"),
                            help="Filter used for --lod 1 through 4. Defaults to project.")
    parser.add_argument("--output", type=Path, help="Output PNG file. Linear RGBA is saved next to it as NumPy data.")
    args = parser.parse_args()
    aspect = resolution[0] / resolution[1]
    width = args.width if args.width is not None else (preview_size[0] if args.height is None else round(args.height * aspect))
    height = args.height if args.height is not None else round(width / aspect)
    if min(width, height, args.samples) < 1:
        parser.error("Choose a positive width, height and sample count.")
    stem = name + ("-primary" if args.primary else "")
    if getattr(args, "lod", 0):
        label = f"L{args.lod}-{args.lod_method or 'project'}"
        asset = ROOT / "build" / "TungstenGPIS" / "lod" / name / (label + ".gpis")
        if not asset.is_file():
            parser.error(f"Missing {asset}. Run python Scene/TungstenGPIS/BakeLOD.py --scene {name} --levels {args.lod}")
        stem += "-" + label
    elif getattr(args, "lod_method", None):
        parser.error("--lod-method requires --lod 1 through 4.")
    if args.renderer == "macrofacet":
        if args.denoise != "off" or args.lattice_mode or args.pair_capacity != pair_capacity:
            parser.error("The Macrofacet renderer does not use lattice options or GPIS first-hit denoising.")
        stem += "-macrofacet-" + (args.phase or "conductor")
        if args.tracking == "delta":
            stem += "-delta"
        if args.direct_only:
            stem += "-direct"
    elif args.phase or args.tracking or args.max_bounces is not None or args.direct_only:
        parser.error("--phase, --tracking, --max-bounces and --direct-only require --renderer macrofacet.")
    if args.lattice_mode:
        stem += f"-lattice{args.lattice_mode}"
    if args.denoise != "off":
        stem += f"-denoise-{args.denoise}"
    output = args.output or ROOT / "build" / "TungstenGPIS" / (stem + ".png")
    if output.suffix.lower() != ".png":
        parser.error("Use a .png extension for --output.")
    import falcor as f
    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=width, height=height, create_window=False, device=device)
    traversal = {"tabulatedOctree": not args.no_octree}
    if args.renderer == "lattice":
        traversal.update(latticePairCapacity=args.pair_capacity, latticeMode=args.lattice_mode)
    else:
        traversal.update(phase=args.phase or "conductor", tracking=args.tracking or "integral", sdfDirectOnly=args.direct_only)
        if args.max_bounces is not None:
            if not 0 <= args.max_bounces <= 128:
                parser.error("--max-bounces must be in [0, 128].")
            traversal["maxBounces"] = args.max_bounces
    if args.octree_sigma is not None:
        traversal["tabulatedOctreeSigma"] = args.octree_sigma
    graph = setup(app.create_render_graph(name), args.primary, renderer=args.renderer, denoise=args.denoise, **traversal)
    hdr_output = "Accumulate.output" if args.denoise == "off" else "Denoise.output"
    graph.mark_output(hdr_output)
    if args.denoise != "off":
        graph.mark_output("Denoise.raw")
    app.render_graph = graph
    app.load_scene(scene)
    app.scene.camera.aspectRatio = width / height
    for _ in range(args.samples):
        app.frame()
    rgba = graph.get_output(hdr_output).to_numpy().reshape(height, width, 4)
    if not np.isfinite(rgba).all():
        raise RuntimeError(f"{name} produced non-finite pixel values.")
    np.save(output.with_suffix(".npy"), rgba)
    if args.denoise != "off":
        raw = graph.get_output("Denoise.raw").to_numpy().reshape(height, width, 4)
        if not np.isfinite(raw).all():
            raise RuntimeError(f"{name} produced non-finite raw radiance.")
        np.save(output.with_suffix(".raw.npy"), raw)
    preview = graph.get_output("Filmic.dst").to_numpy().reshape(height, width, 4)
    write_png = run_path(str(ROOT / "Scene" / "MountainCloud" / "RenderSunrise.py"))["write_png"]
    write_png(output, preview)
    label = (f"lattice mode {args.lattice_mode}" if args.renderer == "lattice"
             else f"macrofacet {traversal['phase']} {traversal['tracking']}")
    print(f"{output} ({width} x {height}, {args.samples} spp, {label})", flush=True)

