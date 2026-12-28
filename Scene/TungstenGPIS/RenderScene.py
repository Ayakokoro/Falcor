"""Shared Mogwai and headless entry for the converted Tungsten GPIS scenes."""

import argparse
import json
import math
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[2]


def render(folder, mogwai, *, resolution, sun_direction, sun_irradiance, ground_albedo, ground_half_extent,
           pair_capacity=16, lattice_base_ell=(0., 0.), default_renderer=None):
    name = folder.name
    cloud = name == "ReCacheCloud"
    scene = folder / (name + ".pyscene")
    asset = folder / (name + ".gpis")
    # Keep the source aspect ratio. Frame size does not change the native volume.
    scale = min(1.0, 320 / max(resolution))
    preview_size = tuple(round(d * scale) for d in resolution)

    def setup(graph, primary=False, renderer="lattice", **traversal):
        if not asset.is_file():
            bake = "Scene/ReCacheCloud/Import.py" if cloud else f"Scene/TungstenGPIS/Bake.py --scene {name}"
            raise FileNotFoundError(f"Missing {asset}. Run python {bake} from the Falcor root.")
        if cloud and renderer != "recache":
            raise ValueError("The ReCacheCloud launcher requires --renderer recache.")
        make_graph = run_path(str(ROOT / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]
        mirror = traversal.get("shaderballReference", False)
        if renderer == "lattice":
            traversal.setdefault("latticePairCapacity", pair_capacity)
            traversal.setdefault("latticeMode", 0)
            traversal.update(sdfBSDF="ggx", latticeBaseEll=lattice_base_ell, latticeSpacingInEll=.5,
                             kernelRadiusInEll=3., sdfSkyLighting=not mirror)
        if renderer in ("lattice", "macrofacet"):
            traversal.update(useRussianRoulette=True, russianRouletteStartBounce=3)
        elif renderer == "recache":
            if traversal.get("fccMode", "off") == "off":
                traversal.setdefault("kappa", 1. if name == "CoffeeMug" else 2.)
            if mirror:
                traversal.update(sdfBSDF="conductor", sdfSkyLighting=False)
                traversal.setdefault("maxScatters", 20)
            elif name == "DragonGPIS" and not traversal.pop("directional", False):
                traversal.update(sdfBSDF="conductor", quadSize=1.)
            if cloud and not mirror:
                traversal.update(sdfBSDF="lambert")
        else:
            raise ValueError("Expected renderer 'lattice', 'macrofacet' or 'recache'.")
        if renderer in ("lattice", "recache"):
            traversal.setdefault("useNEE", True)
            traversal.setdefault("useMIS", True)
            traversal.setdefault("importanceSampleEnv", True)
        pass_type = {"lattice": "LatticeGPISPass", "macrofacet": "MacrofacetGPISPass",
                     "recache": "ReCacheGPISPass"}[renderer]
        # GPIS traces the fields from the binary. The .pyscene supplies the camera
        # and HDR environment. The Dragon ReCache preset also uses the source square emitter.
        return make_graph(
            graph=graph, renderer=pass_type, sdfFile=str(asset.resolve(strict=True)),
            sdfUseSceneEnvMap=not mirror, sdfSunEnabled=not mirror and not cloud and not traversal.get("quadSize"),
            sdfSunDirection=f.float3(*sun_direction), sdfSunIrradiance=f.float3(*sun_irradiance),
            sdfSunSkyScale=1.0, sdfGroundEnabled=not primary and not cloud and not mirror,
            sdfGroundAlbedo=f.float3(*ground_albedo), sdfGroundHalfExtent=ground_half_extent,
            sdfPrimaryAlbedo=primary,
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
                raise ValueError("Lattice mode requires the Lattice renderer.")
            if type(mode) is not int or mode not in (0, 1, 2):
                raise ValueError("Expected lattice mode 0, 1 or 2.")
            graph.get_pass("GPIS").set_properties({"latticeMode": mode})

        return set_lattice_mode

    parser = argparse.ArgumentParser(description=f"Render {name} with Lattice GPIS, Macrofacet or ReCache.")
    parser.add_argument("--renderer", choices=("lattice", "macrofacet", "recache"), default=default_renderer or "lattice")
    parser.add_argument("--fcc-mode", choices=("off", "cached", "direct"), help="FCC tracing in --renderer recache. Default off.")
    parser.add_argument("--fcc-filter", choices=("gaussian", "compact"), help="FCC coefficient filter. Default gaussian.")
    parser.add_argument("--fcc-sparse", action="store_true", help="Use adaptive sparse tiles with --renderer recache --fcc-mode cached.")
    parser.add_argument("--fcc-tile-size", type=int, help="Sparse tile side in finest Cartesian FCC steps (1 to 256, default 16).")
    parser.add_argument("--fcc-realization-cull", action=argparse.BooleanOptionalAction,
                        help="Cull tiles for the current realization with --fcc-sparse (default on).")
    parser.add_argument("--fcc-adaptive", action=argparse.BooleanOptionalAction,
                        help="Enable adaptive traversal with --fcc-sparse (default on).")
    parser.add_argument("--fcc-piece-cache", action=argparse.BooleanOptionalAction,
                        help="Cache FCC tetrahedral cubics per realization with --fcc-sparse (default on).")
    parser.add_argument("--fcc-piece-bounds", action=argparse.BooleanOptionalAction,
                        help="Cull fine cells with Bernstein bounds when --fcc-piece-cache and "
                             "--fcc-realization-cull are active (default on).")
    parser.add_argument("--fcc-hierarchy", action=argparse.BooleanOptionalAction,
                        help="Skip uniform 4x4x4 groups of fine cells with --fcc-realization-cull (default on).")
    parser.add_argument("--fcc-wavefront", action=argparse.BooleanOptionalAction,
                        help="Bin secondary and shadow rays on the GPU with --fcc-sparse (default off).")
    parser.add_argument("--kappa", type=float, help="ReCache voxels per correlation length. Default 2, CoffeeMug 1.")
    parser.add_argument("--max-scatters", type=int, help="ReCache scattering events. Default 2.")
    parser.add_argument("--freeze-realization", action="store_true", help="ReCache diagnostics, trace one fixed surface.")
    parser.add_argument("--tile-bound", action="store_true", help="ReCache paper's per-tile mean gradient bound.")
    parser.add_argument("--nee", action=argparse.BooleanOptionalAction,
                        help="Explicitly sample continuous lights (default on). A directional sun remains explicit.")
    parser.add_argument("--mis", action=argparse.BooleanOptionalAction,
                        help="Combine light and BSDF samples with the power heuristic (default on with NEE).")
    parser.add_argument("--mirror", action="store_true",
                        help="Ideal mirror with a tilted square emitter and no ground. FCC/ReCache retain the global gradient.")
    parser.add_argument("--mirror-size", type=float, help="Square side at fixed power with --mirror (default 1).")
    parser.add_argument("--mirror-env-scale", type=float, help="Constant background scale with --mirror (default 0).")
    parser.add_argument("--cosine-env", action="store_true",
                        help="Use cosine-weighted environment proposals instead of HDR importance sampling.")
    parser.add_argument("--directional", action="store_true", help="Use the existing Dragon GGX and directional light with ReCache.")
    parser.add_argument("--phase", choices=("conductor", "ggx"), help="Macrofacet scattering. Defaults to ideal conductor.")
    parser.add_argument("--tracking", choices=("integral", "delta", "fixed"),
                        help="Macrofacet tracking. Use fixed for pointwise delta with fixed 4^3 bounds on all rays.")
    parser.add_argument("--max-bounces", type=int, help="Macrofacet continuation limit. Defaults to 20.")
    parser.add_argument("--direct-only", action="store_true", help="Macrofacet direct sun diagnostic.")
    parser.add_argument("--width", type=int, help="Preview width. Defaults to 320 pixels on the longer side.")
    parser.add_argument("--height", type=int, help="Defaults to the width divided by the source aspect ratio.")
    parser.add_argument("--samples", type=int, default=32, help="Samples per pixel.")
    parser.add_argument("--primary", action="store_true", help="Show first-hit albedo and save linear coverage in alpha.")
    parser.add_argument("--denoise", choices=("off", "plain", "guided", "stat-depth", "stat-normal", "stat-specular"), default="off",
                        help="Filter HDR radiance before tone mapping and also save the unfiltered .raw.npy. Primary views bypass filtering.")
    parser.add_argument("--no-octree", action="store_true", help="Trace every cell without octree skipping.")
    parser.add_argument("--octree-leaf-size", type=int, choices=(1, 4),
                        help="Minimum octree side in cells. Defaults to 1 for Lattice and 4 for Macrofacet.")
    parser.add_argument("--adaptive-steps", type=int, choices=(0, 2, 4), default=0,
                        help="Test up to 2 or 4 whole knot intervals within one cell. 4 uses a statistical test.")
    parser.add_argument("--node-sigma", type=float, default=0.,
                        help="Cross-voxel statistical margin in standard deviations. Try 6. Zero disables node jumps.")
    parser.add_argument("--lattice-mode", type=int, choices=(0, 1, 2), default=0,
                        help="0 single lattice (default), 1 Tungsten blend, 2 gradient variance matching.")
    parser.add_argument("--pair-capacity", type=int, choices=(16, 32, 64), default=pair_capacity,
                        help="Gaussian pairs cached per ray in mode 0 (scene default %(default)s).")
    parser.add_argument("--knot-subdivisions", type=int, choices=(0, 1, 2), default=0,
                        help="Single-level convolution at voxel faces (0), knots (1) or half steps (2). "
                             "Unsupported length profiles fall back to faces. Source spacing stays at 0.5 ell_min.")
    parser.add_argument("--octree-sigma", type=float, help="Statistical half-band in local sigma for the octree, ReCache or sparse FCC tiles. Sparse FCC defaults to 3.")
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
    if not math.isfinite(args.node_sigma) or args.node_sigma < 0:
        parser.error("--node-sigma must be finite and nonnegative.")
    if args.node_sigma and (args.no_octree or args.renderer != "lattice" or args.lattice_mode or args.knot_subdivisions):
        parser.error("--node-sigma requires the octree and the single-level lattice with face evaluation.")
    stem = name + ("-primary" if args.primary else "")
    if args.mirror:
        if args.renderer == "macrofacet" or args.cosine_env or args.directional or args.fcc_wavefront:
            parser.error("--mirror uses the built-in square light and the non-wavefront Lattice, ReCache or FCC path.")
        if args.renderer == "recache":
            if args.nee or args.mis:
                parser.error("Global mirrors use the cached gradient. Omit --nee and --mis for --mirror.")
            args.nee = args.mis = False
        args.mirror_size = 1. if args.mirror_size is None else args.mirror_size
        args.mirror_env_scale = 0. if args.mirror_env_scale is None else args.mirror_env_scale
        if not 0 < args.mirror_size < math.inf or not 0 <= args.mirror_env_scale < math.inf:
            parser.error("Expected a finite positive --mirror-size and a finite nonnegative --mirror-env-scale.")
        stem += f"-mirror-q{args.mirror_size:g}-env{args.mirror_env_scale:g}"
    elif args.mirror_size is not None or args.mirror_env_scale is not None:
        parser.error("--mirror-size and --mirror-env-scale require --mirror.")
    if getattr(args, "lod", 0):
        label = f"L{args.lod}-{args.lod_method or 'project'}"
        asset = ROOT / "build" / "TungstenGPIS" / "lod" / name / (label + ".gpis")
        if not asset.is_file():
            parser.error(f"Missing {asset}. Run python Scene/TungstenGPIS/BakeLOD.py --scene {name} --levels {args.lod}")
        stem += "-" + label
    elif getattr(args, "lod_method", None):
        parser.error("--lod-method requires --lod 1 through 4.")
    if args.renderer == "macrofacet":
        if args.nee is not None or args.mis is not None or args.cosine_env:
            parser.error("--nee, --mis and --cosine-env apply to Lattice, FCC and ReCache.")
        if args.denoise != "off" or args.lattice_mode or args.pair_capacity != pair_capacity or args.knot_subdivisions or args.adaptive_steps:
            parser.error("The Macrofacet renderer does not use lattice options or GPIS first-hit denoising.")
        stem += "-macrofacet-" + (args.phase or "conductor")
        if args.tracking in ("delta", "fixed"):
            stem += "-" + args.tracking
        if args.direct_only:
            stem += "-direct"
    elif args.phase or args.tracking or args.max_bounces is not None or args.direct_only:
        parser.error("--phase, --tracking, --max-bounces and --direct-only require --renderer macrofacet.")
    fcc = args.fcc_mode in ("cached", "direct")
    if args.fcc_tile_size is not None and not args.fcc_sparse:
        parser.error("--fcc-tile-size requires --fcc-sparse.")
    for option in ("fcc_realization_cull", "fcc_adaptive", "fcc_piece_cache", "fcc_piece_bounds", "fcc_hierarchy",
                   "fcc_wavefront"):
        if getattr(args, option) is not None and not args.fcc_sparse:
            parser.error(f"--{option.replace('_', '-')} requires --fcc-sparse.")
        if args.fcc_sparse and getattr(args, option) is None:
            setattr(args, option, option != "fcc_wavefront")
    if args.fcc_sparse:
        if args.renderer != "recache" or args.fcc_mode != "cached":
            parser.error("--fcc-sparse requires --renderer recache --fcc-mode cached.")
        if args.fcc_tile_size is None:
            args.fcc_tile_size = 16
        if args.octree_sigma is None:
            args.octree_sigma = 3.
        if not 1 <= args.fcc_tile_size <= 256:
            parser.error("--fcc-tile-size must be in [1, 256].")
        if not math.isfinite(args.octree_sigma) or args.octree_sigma <= 0:
            parser.error("--octree-sigma must be finite and positive for sparse FCC.")
    if args.renderer == "recache":
        if args.fcc_filter and not fcc:
            parser.error("--fcc-filter requires --fcc-mode cached or direct.")
        if fcc and (args.kappa is not None or args.tile_bound):
            parser.error("FCC does not use --kappa or --tile-bound.")
        if fcc and args.octree_sigma is not None and not args.fcc_sparse:
            parser.error("In FCC mode, --octree-sigma requires --fcc-sparse.")
        if args.directional and name != "DragonGPIS":
            parser.error("--directional only applies to ReCache Dragon.")
        if (args.denoise != "off" or args.lattice_mode or args.pair_capacity != pair_capacity or args.knot_subdivisions
                or args.adaptive_steps or args.no_octree or args.octree_leaf_size is not None):
            parser.error("ReCache uses its own two-level grid. Disable lattice, octree and denoiser options.")
        stem += f"-fcc-{args.fcc_mode}-{args.fcc_filter or 'gaussian'}" if fcc else "-recache"
        if args.fcc_sparse:
            stem += f"-sparse-t{args.fcc_tile_size}-b{args.octree_sigma:g}-{width}x{height}-{args.samples}spp"
            if not args.fcc_realization_cull:
                stem += "-no-realization-cull"
            if not args.fcc_adaptive:
                stem += "-no-adaptive"
            if not args.fcc_piece_cache:
                stem += "-no-piece-cache"
            if not args.fcc_piece_bounds:
                stem += "-no-piece-bounds"
            if not args.fcc_hierarchy:
                stem += "-no-hierarchy"
            if args.fcc_wavefront:
                stem += "-wave"
            if args.directional:
                stem += "-directional"
            if args.max_scatters is not None:
                stem += f"-s{args.max_scatters}"
        if args.freeze_realization:
            stem += "-frozen"
    elif (args.kappa is not None or args.max_scatters is not None or args.freeze_realization or args.directional
          or args.tile_bound or args.fcc_mode or args.fcc_filter):
        parser.error("ReCache options require --renderer recache.")
    if args.renderer != "macrofacet":
        args.nee = args.nee is not False
        args.mis = args.nee and args.mis is not False
        if args.mirror and args.renderer == "recache":
            stem += "-global"
        elif not args.nee:
            stem += "-no-nee"
        elif not args.mis:
            stem += "-nee-only"
        if args.nee and args.cosine_env:
            stem += "-cosine"
    if args.lattice_mode:
        stem += f"-lattice{args.lattice_mode}"
    if args.octree_leaf_size is not None:
        if args.no_octree:
            parser.error("--octree-leaf-size requires the octree.")
        stem += f"-leaf{args.octree_leaf_size}"
    if args.adaptive_steps:
        if args.lattice_mode or args.knot_subdivisions:
            parser.error("--adaptive-steps requires the single-level lattice with face evaluation.")
        stem += f"-adaptive{args.adaptive_steps}"
    if args.node_sigma:
        stem += f"-node{args.node_sigma:g}"
    if args.knot_subdivisions:
        if args.lattice_mode:
            parser.error("--knot-subdivisions requires --lattice-mode 0.")
        stem += f"-knots{args.knot_subdivisions}"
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
    # Release the importer's temporary buffers before uploading the GPIS grids.
    app.load_scene(scene)
    app.scene.camera.aspectRatio = width / height
    traversal = {"tabulatedOctree": not args.no_octree}
    if args.octree_leaf_size is not None:
        traversal["tabulatedOctreeLeafSize"] = args.octree_leaf_size
    if args.renderer == "lattice":
        traversal.update(latticePairCapacity=args.pair_capacity, latticeMode=args.lattice_mode,
                         latticeKnotSubdivisions=args.knot_subdivisions, latticeAdaptiveSteps=args.adaptive_steps,
                         latticeNodeSigma=args.node_sigma)
    elif args.renderer == "recache":
        traversal = dict(freezeRealization=args.freeze_realization)
        if fcc:
            traversal.update(fccMode=args.fcc_mode, fccFilter=args.fcc_filter or "gaussian")
            if args.fcc_sparse:
                traversal.update(fccSparse=True, fccTileSize=args.fcc_tile_size,
                                 fccRealizationCull=args.fcc_realization_cull, fccAdaptive=args.fcc_adaptive,
                                 fccPieceCache=args.fcc_piece_cache, fccPieceBounds=args.fcc_piece_bounds,
                                 fccHierarchy=args.fcc_hierarchy, fccWavefront=args.fcc_wavefront)
        else:
            traversal["voxelSlope"] = not args.tile_bound
        if args.directional:
            traversal["directional"] = True
        if args.kappa is not None:
            traversal["kappa"] = args.kappa
        if args.max_scatters is not None:
            traversal["maxScatters"] = args.max_scatters
    else:
        traversal.update(phase=args.phase or "conductor", tracking=args.tracking or "integral", sdfDirectOnly=args.direct_only)
        if args.max_bounces is not None:
            if not 0 <= args.max_bounces <= 128:
                parser.error("--max-bounces must be in [0, 128].")
            traversal["maxBounces"] = args.max_bounces
    if args.mirror:
        traversal.update(shaderballReference=True, shaderballSize=args.mirror_size, shaderballEnvScale=args.mirror_env_scale)
        if args.renderer == "lattice":
            traversal["useMirrorNEE"] = True
    if args.renderer != "macrofacet":
        traversal.update(useNEE=args.nee, useMIS=args.mis, importanceSampleEnv=not args.cosine_env)
    if args.octree_sigma is not None:
        traversal["band" if args.renderer == "recache" else "tabulatedOctreeSigma"] = args.octree_sigma
    graph = setup(app.create_render_graph(name), args.primary, renderer=args.renderer, denoise=args.denoise, **traversal)
    hdr_output = "Accumulate.output" if args.denoise == "off" else "Denoise.output"
    graph.mark_output(hdr_output)
    if args.denoise != "off":
        graph.mark_output("Denoise.raw")
    app.render_graph = graph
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
    if args.renderer == "recache":
        opts = graph.get_pass("GPIS").properties
        method = f"FCC {opts['fccMode']} {opts['fccFilter']}" if fcc else f"ReCache kappa {opts['kappa']}"
        if args.fcc_sparse:
            method += f" sparse, tile {opts['fccTileSize']}, band {opts['band']:g} sigma"
            method += f", realization culling {opts['fccRealizationCull']}, adaptive {opts['fccAdaptive']}"
            method += f", requested piece cache {opts['fccPieceCache']}, piece bounds {opts['fccPieceBounds']}"
            method += f", hierarchy {opts['fccHierarchy']}, wavefront {opts['fccWavefront']}"
            record = dict(scene=name, asset=str(asset), width=width, height=height, args=vars(args),
                          pass_settings={key: opts[key] for key in ("fccMode", "fccFilter", "fccSparse", "fccTileSize",
                                                                     "fccRealizationCull", "fccAdaptive",
                                                                     "fccPieceCache", "fccPieceBounds", "fccHierarchy", "fccWavefront",
                                                                     "band", "maxScatters", "freezeRealization",
                                                                     "useNEE", "useMIS", "importanceSampleEnv")})
            output.with_suffix(".json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        label = f"{method}, {opts['maxScatters']} scatter events, frozen {opts['freezeRealization']}"
        print(f"{output} ({width} x {height}, {args.samples} spp, {label})", flush=True)
        return
    label = (f"lattice mode {args.lattice_mode}, adaptive steps requested {args.adaptive_steps}" if args.renderer == "lattice"
             else f"macrofacet {traversal['phase']} {traversal['tracking']}")
    if args.mirror:
        label += f", mirror, side {args.mirror_size:g}, env {args.mirror_env_scale:g}, NEE {args.nee}, MIS {args.mis}"
    if args.no_octree:
        label += ", octree off"
    else:
        leaf_size = graph.get_pass("GPIS").properties["tabulatedOctreeLeafSize"]
        label += f", {leaf_size}^3 leaves"
    if args.node_sigma:
        label += f", node margin {args.node_sigma:g} sigma"
    print(f"{output} ({width} x {height}, {args.samples} spp, {label})", flush=True)

