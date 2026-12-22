"""First-hit albedo against deterministic visible-interval integration of the original triangle profile."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import falcor as f
import numpy as np

from Generate import HERE, YARN_SLOPE, asset_dir, atlas, linear, display, write_png
from RenderGPIS import SEED, view
from RenderJoint import SCENE, LEVELS, joint_setup
from Report import mask
from Validate import key, integrate_mesh, mean_plane

DEST = HERE.parents[1] / "build" / "JointGrid" / "comparison"
ANGLES = (-45, 0, 45, 180)


def print_mix(angle, c, a, b):
    """Project linear RGB on the A-to-B template direction, not a visibility probability."""
    if angle == 180:
        return None
    return float(((c-a)*(b-a)).sum()/np.square(b-a).sum())


def references(args):
    texture = linear(atlas())
    data = {}
    summary = {}
    for angle in args.angles:
        source = asset_dir(args.yarn_slope) / "views" / key(angle)
        cached = False
        if angle != 180 and (source / "flat.npz").exists() and (source / "integrated.npz").exists():
            with np.load(source / "flat.npz") as r:
                plane, a, b = r["rgba"], r["a"], r["b"]
            with np.load(source / "integrated.npz") as r:
                rgba = r["rgba"]
            cached = plane.shape[:2] == (args.height, args.width) and rgba.shape == plane.shape
        if not cached:
            plane, a, b = mean_plane(args, 0 if angle == 180 else angle, False, texture)
            if angle == 180:
                # The back is uniformly printed. Use only the eroded interior.
                rgba = plane.copy()
                rgba[..., :3] = texture[2, 2] * plane[..., 3:4]
            else:
                integrate_mesh(args, [(angle, False)])
                with np.load(args.output / key(angle) / "integrated.npz") as r:
                    rgba = r["rgba"]
        roi = mask(plane[..., 3])
        assert np.max(abs(rgba[roi, 3]-1)) < .01
        data[angle] = roi, rgba[roi, :3]/rgba[roi, 3:4], a[roi], b[roi]
        summary[angle] = dict(mix=print_mix(angle, *data[angle][1:]), pixels=int(roi.sum()))
        write_png(args.output / f"mesh-{angle}.png", display(rgba))
    (args.output / "reference.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return data


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    refs = references(args)
    app = f.Testbed(width=args.width, height=args.height, create_window=False,
                    device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    records = []
    for engine in args.engines:
        macro = engine == "macro"
        graph = app.create_render_graph(engine)
        gp, acc = joint_setup(graph, macro=macro, raw=True, field=args.fields / f"Joint-{args.levels[0]}.gpis")
        if not macro:
            gp.set_properties({"jointRaySpacing": args.directional})
        app.render_graph = graph

        def read(name):
            pixels = graph.get_output(name).to_numpy().reshape(args.height, args.width, 4).copy()
            if not np.isfinite(pixels).all():
                raise RuntimeError(f"Nonfinite {engine} pixels")
            return pixels

        for n in args.levels:
            depth = None
            fields = [(args.fields, args.modes)]
            if args.local is not None:
                fields.append((args.local, (1,)))
            for directory, modes in fields:
                gp.set_properties({"sdfFile": str(directory / f"Joint-{n}.gpis")})
                view(app.scene.camera, -37)
                for mode in range(3):
                    gp.set_properties(dict(jointMaterialMode=mode, sdfPrimaryDistance=True, seed=SEED))
                    app.frame()
                    frame = read("GPIS.color")
                    if not np.any(frame[..., 3] > 0.):
                        raise RuntimeError("Empty depth")
                    if depth is not None:
                        np.testing.assert_array_equal(depth, frame[..., 3])
                    depth = frame[..., 3]
                print("identical depths", engine, directory, n, flush=True)
                for angle in args.angles:
                    view(app.scene.camera, angle)
                    roi, ref, a, b = refs[angle]
                    for mode in modes:
                        label = ("mean", "joint", "noise")[mode] if directory == args.fields else "local"
                        stem = f"{engine}-{n}-{angle}-{label}"
                        gp.set_properties(dict(jointMaterialMode=mode, sdfPrimaryDistance=False, seed=SEED))
                        acc.reset()
                        app.frame()
                        read("GPIS.color")
                        gp.set_properties(dict(seed=SEED))
                        acc.reset()
                        t = perf_counter()
                        for _ in range(args.spp):
                            app.frame()
                        image = read("Accumulate.output")
                        ms = (perf_counter()-t)*1000./args.spp
                        if image[..., :3].min() < -1.e-5 or image[..., :3].max() > 1.001 or image[roi, 3].min() < .99:
                            raise RuntimeError(f"Invalid {stem} minimum coverage {image[roi, 3].min()}, "
                                               f"RGB range [{image[..., :3].min()}, {image[..., :3].max()}]")
                        c = image[roi, :3]/image[roi, 3:4]
                        mix = print_mix(angle, c, a, b)
                        mae = float(np.abs(c-ref).mean())
                        np.savez_compressed(args.output / f"{stem}.npz", rgba=image, spp=args.spp, seed=SEED)
                        write_png(args.output / f"{stem}.png", display(image))
                        records.append(dict(engine=engine, width=args.width, spp=args.spp, nodes=n, angle=angle,
                                            directional=args.directional and not macro, mode=label, mae=mae, mix=mix,
                                            frame_ms=ms, coverage=float(image[roi, 3].mean())))
                        (args.output / "metrics.json").write_text(json.dumps(records, indent=2), encoding="utf8")
                        print(f"result {stem} {ms:.2f} ms/frame, MAE {mae:.6f}, mix {mix}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, default=HERE)
    parser.add_argument("--local", type=Path, help="Compare the same fields before the interpolation-aware solve")
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--engines", choices=("lattice", "macro"), nargs="+", default=("lattice", "macro"))
    parser.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    parser.add_argument("--angles", type=int, nargs="+", default=ANGLES)
    parser.add_argument("--modes", type=int, choices=(0, 1, 2), nargs="+", default=(0, 1))
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--directional", action="store_true", help="Use the per-ray bound for both Lattice spacings")
    args = parser.parse_args()
    if args.spp < 1:
        parser.error("spp must be positive")
    args.fields = args.fields.resolve()
    args.output = args.output.resolve()
    if args.local:
        args.local = args.local.resolve()
    args.width, args.height = 224, 140
    args.yarn_slope, args.order, args.vertical = YARN_SLOPE, 2, 8
    run(args)
