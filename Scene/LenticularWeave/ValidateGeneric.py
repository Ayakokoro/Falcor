"""Compare a standard JGP1 textured-mesh bake with the pleat-aware control.

No profile or template enters fitting here. Templates are used only for scoring
the fixed views. The same camera, ray-spacing policy and seed apply to all runs.
"""

import argparse
import json
from pathlib import Path

import falcor as f
import numpy as np

from Generate import display, write_png
from RenderGPIS import SEED, view
from RenderJoint import SCENE, joint_setup
from ValidateJoint import references


def score(rgba, reference):
    roi, gt, a, b = reference
    array = rgba[roi].astype(np.float64)
    rgb, alpha = array[:, :3], array[:, 3:4]
    assert np.isfinite(rgba).all() and rgba.min() >= -1.0e-5 and rgba.max() <= 1.0001
    # Include misses in the fixed evaluation area. The foreground-only score
    # weights each pixel by hit probability instead of rejecting faint ones.
    contrast = b - a
    energy = (alpha * contrast**2).sum()
    return dict(
        pixels=int(roi.sum()),
        coverage=float(alpha.mean()),
        black=float(abs(rgb - gt).mean()),
        white=float(abs(rgb + (1.0 - alpha) - gt).mean()),
        hit=float(abs(rgb - alpha * gt).sum() / (3 * alpha.sum())) if alpha.sum() else None,
        mix=float(((rgb - alpha * a) * contrast).sum() / energy) if energy > 1.0e-12 else None,
    )


def render(args):
    args.output.mkdir(parents=True, exist_ok=True)
    refs = references(args)
    app = f.Testbed(
        width=args.width, height=args.height, create_window=False, device=f.Device(type=f.DeviceType.D3D12)
    )
    app.load_scene(SCENE)
    for engine in args.engines:
        macro = engine == "macro"
        graph = app.create_render_graph(engine)
        field = args.fields / f"{args.prefix}-{args.levels[0]}.gpis"
        gp, acc = joint_setup(graph, macro=macro, raw=True, field=field)
        if not macro:
            gp.set_properties(dict(jointRaySpacing=True))
        app.render_graph = graph

        def read(name):
            return graph.get_output(name).to_numpy().reshape(args.height, args.width, 4).copy()

        for n in args.levels:
            field = args.fields / f"{args.prefix}-{n}.gpis"
            if not field.is_file():
                raise FileNotFoundError(field)
            gp.set_properties(dict(sdfFile=str(field)))
            # The independent and full fits have identical geometry. Compare
            # a paired raw depth frame for each view to catch stale state.
            for angle in args.angles:
                view(app.scene.camera, angle)
                gp.set_properties(dict(jointMaterialMode=1, sdfPrimaryDistance=True, seed=args.seed))
                app.frame()
                depth = read("GPIS.color")[..., 3]
                assert np.isfinite(depth).all()
                name = f"{engine}-{n}-{angle}"
                if args.match:
                    with np.load(args.match / (name + ".npz")) as other:
                        np.testing.assert_array_equal(depth, other["depth"])
                gp.set_properties(dict(sdfPrimaryDistance=False, seed=args.seed))
                acc.reset()
                app.frame()
                read("GPIS.color")
                gp.set_properties(dict(seed=args.seed))
                acc.reset()
                for _ in range(args.spp):
                    app.frame()
                image = read("Accumulate.output")
                stats = score(image, refs[angle])
                if angle == 180:
                    stats["mix"] = None
                if args.match:
                    with np.load(args.match / (name + ".npz")) as other:
                        np.testing.assert_array_equal(image[..., 3], other["rgba"][..., 3])
                np.savez_compressed(args.output / (name + ".npz"), rgba=image, depth=depth)
                write_png(args.output / (name + ".png"), display(image))
                measurement = dict(engine=engine, nodes=n, angle=angle, spp=args.spp, seed=args.seed, **stats)
                (args.output / (name + ".json")).write_text(
                    json.dumps(measurement, indent=2), encoding="utf8"
                )
                print(
                    name,
                    "C",
                    round(stats["coverage"], 4),
                    "MAE",
                    round(stats["black"], 5),
                    "B",
                    stats["mix"],
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, required=True)
    p.add_argument("--prefix", default="Joint", help="Filename stem before the node count")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--match", type=Path, help="Require paired geometry and per-pixel coverage with this run")
    p.add_argument("--levels", type=int, nargs="+", default=[233, 117, 59])
    p.add_argument("--angles", type=int, nargs="+", default=[-45, 0, 45, 180])
    p.add_argument("--engines", nargs="+", choices=["lattice", "macro"], default=["lattice", "macro"])
    p.add_argument("--spp", type=int, default=64)
    p.add_argument(
        "--reference-slope",
        type=float,
        default=0.85,
        help="Select only the mesh reference. Never used in the generic bake.",
    )
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    if args.spp < 1:
        p.error("Use positive spp")
    args.fields = args.fields.resolve()
    args.output = args.output.resolve()
    args.width, args.height = 224, 140
    args.yarn_slope, args.order, args.vertical = args.reference_slope, 2, 8
    render(args)


if __name__ == "__main__":
    main()
