"""Validate the flat weave on unseen views, including a rotation along the folds."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import falcor as f
import numpy as np

from BakeFlat import TRAIN
from Generate import HERE, YARN_SLOPE, atlas, display, linear, write_png
from Reference import project
from RenderGPIS import DISTANCE, SEED, SPAN, view
from RenderJoint import LEVELS, SCENE, flat_atlas, flat_setup, joint_setup
from Report import mask
from Validate import mean_plane
from ValidateJoint import ANGLES, print_mix, references

DEST = HERE.parents[1] / "build" / "JointGrid" / "flat"


def targets(args):
    data = {(angle, False): record for angle, record in references(args).items()}
    texture = linear(atlas())
    flat, a, b = mean_plane(args, 45, True, texture)
    roi = mask(flat[..., 3])
    image = project(args, 45, True, texture, DISTANCE, SPAN, args.order, args.vertical)
    assert image[roi, 3].min() >= .99
    data[45, True] = roi, image[roi, :3]/image[roi, 3:4], a[roi], b[roi]
    write_png(args.output / "mesh-z45.png", display(image))
    return data


def lighting(args, app, refs):
    """Transfer the fixed beta to Lambert top lighting. Evaluate linear radiance before display."""
    texture = linear(atlas())
    angles = (-45, 0, 45)
    records = []
    targets = {}
    for angle in angles:
        roi = refs[angle, False][0]
        ref = project(args, angle, False, texture, DISTANCE, SPAN, args.order, args.vertical,
                      top_irradiance=4.)
        targets[angle] = ref[roi, :3]/ref[roi, 3:4]
        write_png(args.output / f"lit-mesh-{angle}.png", display(ref))
        np.savez_compressed(args.output / f"lit-mesh-{angle}.npz",
                            rgba=ref[..., :4], b_visibility=ref[..., 4])
    for label in ("flat", "full", "macro", "lattice"):
        print("Direct light", label, flush=True)
        graph = app.create_render_graph("Top light / " + label)
        if label in ("flat", "full"):
            renderer, acc = flat_setup(graph, n=101 if label == "flat" else 800, folder=args.fields)
            renderer.set_properties(dict(sdfPrimaryAlbedo=False, sdfSunEnabled=True))
        else:
            renderer, acc = joint_setup(graph, field=HERE / "Joint-101.gpis", macro=label == "macro",
                                        albedo=False)
        app.render_graph = graph
        for angle in angles:
            view(app.scene.camera, angle)
            renderer.set_properties({"seed": SEED})
            acc.reset()
            for _ in range(args.spp):
                app.frame()
            image = graph.get_output("Accumulate.output").to_numpy().reshape(args.height, args.width, 4).copy()
            if not np.isfinite(image).all() or image[..., :3].min() < -1.e-6:
                raise RuntimeError(f"Invalid radiance {label}, {angle}")
            rgb = image[refs[angle, False][0], :3]
            ref = targets[angle]
            assert rgb.mean() > 0.
            if label in ("flat", "full"):
                n = 101 if label == "flat" else 800
                with np.load(args.output / f"flat-{n}-{angle}-directional.npz") as a:
                    predicted = a["rgba"][refs[angle, False][0], :3] * (4./np.pi)
                np.testing.assert_allclose(rgb, predicted, atol=1.e-5)
            row = dict(label=label, angle=angle, spp=args.spp, mae=float(np.abs(rgb-ref).mean()),
                       avg=float(rgb.mean()), ref_avg=float(ref.mean()))
            records.append(row)
            print(row, flush=True)
            write_png(args.output / f"lit-{label}-{angle}.png", display(image))
            np.savez_compressed(args.output / f"lit-{label}-{angle}.npz", rgba=image, seed=SEED, spp=args.spp)
    (args.output / "lighting.json").write_text(json.dumps(records, indent=2), encoding="utf8")


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    params = json.loads((args.fields / "FlatFit.json").read_text(encoding="utf8"))
    if tuple(params["angles"]) != TRAIN or set(args.angles).intersection(params["angles"]):
        raise ValueError("The flat control must be fitted on the six training views only")
    beta = params["beta"]
    if not 0. < beta < 16. or params["train_mse"] >= params["mean_mse"]:
        raise ValueError("The fitted response did not improve on equal mixing")
    refs = targets(args)
    app = f.Testbed(width=args.width, height=args.height, create_window=False,
                    device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    graph = app.create_render_graph("Flat directional albedo")
    plane, acc = flat_setup(graph, folder=args.fields, raw=True)
    app.render_graph = graph

    def read(name):
        frame = graph.get_output(name).to_numpy().reshape(args.height, args.width, 4).copy()
        if not np.isfinite(frame).all():
            raise ValueError("Invalid flat-sheet frame")
        return frame

    rows, depths = [], {}
    for n in (*LEVELS, 800):
        plane.set_properties(dict(atlasFile=flat_atlas(n, args.fields)))
        for (angle, along), (roi, ref, a, b) in refs.items():
            tag = f"z{angle}" if along else str(angle)
            view(app.scene.camera, angle, along=along)
            for mode, value in [("mean", 0.), ("directional", beta)]:
                plane.set_properties(dict(seed=SEED, beta=value, sdfPrimaryDistance=True))
                app.frame()
                first = read("Flat.color")
                if tag in depths:
                    np.testing.assert_array_equal(depths[tag], first[..., 3])
                else:
                    depths[tag] = first[..., 3].copy()
                if not np.all(first[roi, 3] > 0.):
                    raise ValueError("Mean sheet must have interior hits")
                plane.set_properties(dict(seed=SEED, sdfPrimaryDistance=False))
                acc.reset()
                t = perf_counter()
                for _ in range(args.spp):
                    app.frame()
                image = read("Accumulate.output")
                ms = (perf_counter()-t)*1000./args.spp
                if image[roi, 3].min() < .99 or image.min() < -1.e-6 or image.max() > 1.00001:
                    raise ValueError("Unexpected coverage or colour")
                rgb = image[roi, :3]/image[roi, 3:4]
                mae = float(np.abs(rgb-ref).mean())
                mix = print_mix(angle, rgb, a, b)
                if angle == 180:
                    np.testing.assert_allclose(rgb, ref, atol=1.e-5)
                stem = f"flat-{n}-{tag}-{mode}"
                write_png(args.output / f"{stem}.png", display(image))
                np.savez_compressed(args.output / f"{stem}.npz", rgba=image, seed=SEED, spp=args.spp)
                rows.append(dict(engine="flat", width=args.width, nodes=n, mode=mode, beta=value,
                                 angle=angle, along=along, spp=args.spp, frame_ms=ms, mae=mae, mix=mix,
                                 ref_mix=print_mix(angle, ref, a, b), coverage=float(image[roi, 3].mean())))
                print(stem, f"mae={mae:.6f}", f"mix={mix}", flush=True)

    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(f"Passed {len(rows)} renders with invariant flat depth", flush=True)
    if args.lighting:
        lighting(args, app, refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--fields", type=Path, default=HERE)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--lighting", action="store_true", help="Also compare direct overhead light at 101 X nodes")
    args = parser.parse_args()
    if args.spp < 1:
        parser.error("spp must be positive")
    args.width, args.height, args.angles = 224, 140, ANGLES
    args.yarn_slope, args.order, args.vertical = YARN_SLOPE, 2, 8
    args.fields = args.fields.resolve()
    run(args)
