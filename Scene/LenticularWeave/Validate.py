"""Headless multi-view measurement. Run from a Falcor Release Python environment."""
import argparse
import math
from pathlib import Path
from time import perf_counter

import falcor as f
import numpy as np

from Generate import FIELD, SCENE, HEIGHT, WIDTH, YARN_SLOPE, asset_dir, atlas, display, generate, linear, write_png
from RenderGPIS import SEED, DISTANCE, SPAN, setup, view
from Reference import project

# Renderer, separate geometry kernels, material code. All treatments keep
# the same atlas, projected footprint, nominal field and derivative variance.
CASES = {
    "average": (False, False, 0), "single": (False, False, 1),
    "dualTotal": (False, True, 1), "dual": (False, True, 2),
    "switch1": (False, False, 3), "switchTotal": (False, True, 3), "switch2": (False, True, 4),
    "macroTotal": (True, True, 1), "macro": (True, True, 2),
    "macroSwitchTotal": (True, True, 3), "macroSwitch": (True, True, 4),
}
ANGLES = (-60, -45, -30, -15, 0, 15, 30, 45, 60)
LIT = (-45, 0, 45)


def key(angle, along=False):
    return ("z" if along else "x") + f"{angle:+03d}"


def pixels(graph, slot, args):
    a = graph.get_output(slot).to_numpy().reshape(args.height, args.width, -1).copy()
    if not np.isfinite(a).all():
        raise RuntimeError(f"Non-finite {slot}")
    return a


def save(args, tag, name, rgba, **extra):
    if not np.isfinite(rgba).all():
        raise ValueError(f"Non-finite {tag}/{name}")
    folder = args.output / tag
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{name}.npz", rgba=rgba.astype(np.float32), **extra)
    write_png(folder / f"{name}.png", display(rgba))


def same_hit_check(app, graph, gp, args, macro):
    """A change of material must preserve every primary hit, including misses."""
    view(app.scene.camera, 37)
    for dual in (False, True):
        depth0 = None
        for mode in (0, 1, 2, 3, 4):
            gp.set_properties(dict(seed=SEED, weaveMode=mode, weaveDual=dual, sdfPrimaryDistance=True))
            app.frame()
            depth = pixels(graph, "GPIS.color", args)[..., 3]
            if not np.all((depth == -1) | (depth > 0)) or not np.any(depth > 0):
                raise RuntimeError("Invalid first-hit distances")
            if depth0 is not None and not np.array_equal(depth, depth0):
                raise RuntimeError(f"Material changed a first-hit distance, {macro=} {dual=} {mode=}")
            depth0 = depth
    print(f"Checked identical depth for all five material modes, {macro=}", flush=True)


def render_fields(app, args, views, lit=False):
    app.resize_frame_buffer(args.width, args.height)
    for macro in (False, True):
        graph = app.create_render_graph(f"Weave-{macro}-{lit}")
        gp, acc = setup(graph, macro=macro, raw=True, albedo=not lit, field=args.field)
        app.render_graph = graph
        if not lit:
            same_hit_check(app, graph, gp, args, macro)
        cases = [(name, dual, mode) for name, (mac, dual, mode) in CASES.items() if mac == macro
                 and (not lit or name in ("single", "switchTotal", "switch2", "macroSwitchTotal", "macroSwitch"))
                 and (not args.cases or name in args.cases)]
        if not cases:
            continue
        for angle, along in views:
            tag = key(angle, along)
            view(app.scene.camera, angle, along=along)
            for case, dual, mode in cases:
                name = ("lit-" if lit else "") + case
                gp.set_properties(dict(weaveMode=mode, weaveDual=dual, seed=args.seed, sdfPrimaryDistance=False))
                acc.reset()
                # Drain startup/compile work before timing, then restart the seed.
                app.frame()
                pixels(graph, "GPIS.color", args)
                gp.set_properties(dict(seed=args.seed))
                acc.reset()
                start = perf_counter()
                for _ in range(args.spp):
                    app.frame()
                image = pixels(graph, "Accumulate.output", args)
                ms = 1000*(perf_counter()-start)/args.spp
                if not lit and (image[..., :3].min() < -1.e-5 or image[..., :3].max() > 1.001
                                or image[args.height//2, args.width//2, 3] < .99):
                    raise RuntimeError(f"Invalid albedo {tag}/{name}")
                save(args, tag, name, image, spp=args.spp, frame_ms=ms, seed=args.seed)
                print(f"Render {tag:5} {name:17} {ms:.3f} ms/frame", flush=True)


def triangle_graph(app, samples, bounces):
    graph = app.create_render_graph(f"Triangle lighting {bounces}")
    graph.create_pass("V", "VBufferRT", {"samplePattern": "Stratified", "sampleCount": samples})
    graph.create_pass("PT", "PathTracer", dict(samplesPerPixel=1, maxSurfaceBounces=bounces))
    acc = graph.create_pass("A", "AccumulatePass", dict(precisionMode="Single"))
    graph.add_edge("V.vbuffer", "PT.vbuffer")
    graph.add_edge("V.viewW", "PT.viewW")
    graph.add_edge("PT.color", "A.input")
    graph.mark_output("A.output")
    app.render_graph = graph
    return graph, acc


def render_pt(app, args, views):
    graph, acc = triangle_graph(app, args.pt_spp, 0)
    for angle, along in views:
        view(app.scene.camera, angle, along=along)
        acc.reset()
        for _ in range(args.pt_spp):
            app.frame()
        rgb = pixels(graph, "A.output", args)
        if not (rgb[..., :3].max() > .05):
            raise RuntimeError("Empty PT result")
        save(args, key(angle, along), "lit-pt", rgb, spp=args.pt_spp)
        print("Render", key(angle, along), "PT", flush=True)


def detail(app, args):
    """Resolved triangle views for inspection only, outside the error metric."""
    width, height, spp = 864, 324, 64
    app.resize_frame_buffer(width, height)
    graph, acc = triangle_graph(app, spp, 2)
    camera = app.scene.camera
    camera.nearPlane = .0001
    camera.aspectRatio = width/height
    camera.frameHeight = 24.
    camera.up = f.float3(0, 1, 0)
    for name, position, target, lens in (
        ("detail", (-.785, .032, -.474), (-.78, 0., -.525), 103.),
        ("edge", (-.78, .017, -.675), (-.78, 0., -.618), 83.),
    ):
        camera.position, camera.target = f.float3(*position), f.float3(*target)
        camera.focalLength = lens
        acc.reset()
        for _ in range(spp):
            app.frame()
        image = graph.get_output("A.output").to_numpy().reshape(height, width, 4).copy()
        if image[..., :3].max() < .05:
            raise RuntimeError("Empty inspection view")
        save(args, "geometry", name, image, spp=spp)
        print("Render triangle inspection", name, flush=True)


def fetch(img, u, v):
    """Bilinear lookup in linear space, given texel-center coordinates."""
    u, v = np.clip(u, 0, img.shape[1]-1), np.clip(v, 0, img.shape[0]-1)
    i, j = u.astype(np.int32), v.astype(np.int32)
    ii, jj = np.minimum(i+1, img.shape[1]-1), np.minimum(j+1, img.shape[0]-1)
    fx, fy = (u-i)[..., None], (v-j)[..., None]
    return ((1-fy)*((1-fx)*img[j, i] + fx*img[j, ii])
            + fy*((1-fx)*img[jj, i] + fx*img[jj, ii]))


def accumulate(image, u, v, data):
    """Reconstruct the GPIS unit tent from uniform sensor samples."""
    height, width, channels = image.shape
    i, j = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
    if i.min() < 0 or i.max() >= width-1 or j.min() < 0 or j.max() >= height-1:
        raise ValueError("Need one sensor pixel of margin around the sampler")
    for a in (i, i+1):
        for b in (j, j+1):
            index = b*width+a
            w = (1-np.abs(u-a))*(1-np.abs(v-b))
            for k in range(channels):
                image[..., k] += np.bincount(index, w*data[:, k], minlength=width*height).reshape(height, width)


def planar(u, v, args, angle, along):
    """Inverse perspective projection onto the smooth y=0 mean plane."""
    s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    x = (u-.5*(args.width-1))*SPAN/args.height
    z = (v-.5*(args.height-1))*SPAN/args.height
    if along:
        z = z / (c + s*z/DISTANCE)
        x = x * (1-s*z/DISTANCE)
    else:
        x = x / (c + s*x/DISTANCE)
        z = z * (1-s*x/DISTANCE)
    return x/WIDTH+.5, z/HEIGHT+.5


def mean_plane(args, angle, along, texture, rate=8):
    """Deterministic mean geometry + mean material, with the same tent."""
    h, w = args.height, args.width
    out = np.zeros((h, w, 7), np.float64)
    th, tw = texture.shape[:2]
    tw //= 2
    for k in range(0, h, 16):
        v, u = np.mgrid[k*rate:min(h,k+16)*rate, :w*rate]
        u, v = (u+.5)/rate-.5, (v+.5)/rate-.5
        x, z = planar(u, v, args, angle, along)
        inside = (x >= 0) & (x <= 1) & (z >= 0) & (z <= 1)
        if not inside.any():
            continue
        x, z = x[inside]*(tw-1), z[inside]*(th-1)
        data = np.column_stack((fetch(texture, x, z), fetch(texture, x+tw, z), np.ones(len(x))))
        accumulate(out, u[inside], v[inside], data)
    out /= rate*rate
    a, b, cover = out[..., :3], out[..., 3:6], out[..., 6]
    return np.dstack((.5*(a+b), cover)), a, b


def render_mesh(app, args, views):
    # Stratify the GBuffer sample over a finer sensor and across frames.
    # Keeping each projected sample and its actual mesh UV avoids texture
    # mip bleed between the two prints and isolates the first-hit quantity.
    factor = 4
    if args.mesh_spp % factor**2 or not 1 <= args.mesh_spp // factor**2 <= 256:
        raise ValueError("Mesh samples must be a multiple of 16 in [16, 4096]")
    count = args.mesh_spp // factor**2
    app.resize_frame_buffer(args.width*factor, args.height*factor)
    graph = app.create_render_graph("Triangle albedo")
    graph.create_pass("Mesh", "GBufferRT", dict(samplePattern="Stratified", sampleCount=count))
    graph.mark_output("Mesh.posW")
    graph.mark_output("Mesh.texC")
    app.render_graph = graph
    texture = linear(atlas())
    for angle, along in views:
        tag = key(angle, along)
        view(app.scene.camera, angle, along=along)
        s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
        total = np.zeros((args.height, args.width, 5), dtype=np.float64)
        for _ in range(count):
            app.frame()
            pos = graph.get_output("Mesh.posW").to_numpy()
            hit = pos[..., 3] > 0.
            x, y, z = pos[hit, :3].T.astype(np.float64)
            uv = graph.get_output("Mesh.texC").to_numpy()[hit]
            if not np.all(np.isfinite(uv)) or not len(x):
                raise ValueError("Invalid mesh UV")
            scale = (args.height*DISTANCE/SPAN)/(DISTANCE - c*y - s*(z if along else x))
            u = (x if along else c*x-s*y)*scale + .5*(args.width-1)
            v = (c*z-s*y if along else z)*scale + .5*(args.height-1)
            colors = fetch(texture, uv[:, 0]*texture.shape[1]-.5, uv[:, 1]*texture.shape[0]-.5)
            data = np.column_stack((colors, np.ones(len(x)), uv[:, 0] >= .5))
            accumulate(total, u, v, data)
        total /= args.mesh_spp
        flat, a, b = mean_plane(args, angle, along, texture)
        save(args, tag, "flat", flat, a=a.astype("f"), b=b.astype("f"), spp=64)
        save(args, tag, "mesh", total[..., :4], b_visibility=total[..., 4].astype("f"), spp=args.mesh_spp)
        print("Render", tag, "mesh", flush=True)


def integrate_mesh(args, views):
    texture = linear(atlas())
    for angle, along in views:
        tag = key(angle, along)
        total = project(args, angle, along, texture, DISTANCE, SPAN, args.order, args.vertical)
        save(args, tag, "integrated", total[..., :4], b_visibility=total[..., 4].astype("f"),
             order=args.order, vertical=args.vertical)
        print("Integrated", tag, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--spp", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--mesh-spp", type=int, default=256)
    parser.add_argument("--pt-spp", type=int, default=256)
    parser.add_argument("--angles", type=int, nargs="+", default=ANGLES)
    parser.add_argument("--cases", choices=tuple(CASES), nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--yarn-slope", type=float, default=YARN_SLOPE)
    parser.add_argument("--stage", choices=("all", "mesh", "gp", "lit", "pt", "integrate", "detail"), default="all")
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--vertical", type=int, default=8)
    parser.add_argument("--no-along", action="store_true")
    args = parser.parse_args()
    if args.width < 64 or args.width % 8 or min(args.mesh_spp, args.spp, args.pt_spp, args.vertical, args.order) < 1:
        parser.error("Use a width divisible by eight and positive sample counts")
    if args.pt_spp > 256 or any(abs(a) > 70 for a in args.angles):
        parser.error("PT uses at most 256 unique camera samples. Use angles within +/-70 degrees")
    args.height = args.width*5//8
    assets = asset_dir(args.yarn_slope)
    args.field = assets / FIELD.name
    args.output = args.output or assets / "views"
    scene = SCENE if args.yarn_slope == YARN_SLOPE else assets / SCENE.name
    need_mesh = (not scene.with_suffix(".obj").exists() or not scene.with_name("Albedo.png").exists()
                 or (args.yarn_slope != YARN_SLOPE and args.stage in ("all", "mesh", "pt")))
    if need_mesh or args.stage in ("all", "gp", "lit"):
        generate(need_mesh, args.yarn_slope)
    args.output.mkdir(parents=True, exist_ok=True)
    views = [(a, False) for a in args.angles]
    if not args.no_along:
        views += [(45, True)]
    lit = [(a, False) for a in args.angles if a in LIT]
    if args.stage in ("all", "integrate"):
        integrate_mesh(args, views)
    if args.stage == "integrate":
        return
    app = f.Testbed(width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(scene)
    if args.stage in ("gp", "all"):
        render_fields(app, args, views)
    if args.stage in ("lit", "all"):
        render_fields(app, args, lit, lit=True)
    if args.stage in ("pt", "all"):
        render_pt(app, args, lit)
    if args.stage in ("mesh", "all"):
        render_mesh(app, args, views)
    if args.stage in ("detail", "all"):
        detail(app, args)
    print("Finished", args.stage, flush=True)


if __name__ == "__main__":
    main()
