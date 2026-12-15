"""Bake and render the crossing checkerboards. Run each stage in a separate process."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from BakeGPIS import HERE, OUT, ROTATION, prepare, publish
from Generate import crossed_boards, generate


CASES = {"aligned": (0, 0), "complement": (0, 1)}
VARIANTS = ("joint", "signed")


def scene(folder, boards, parity):
    folder.mkdir(parents=True, exist_ok=True)
    generate(folder, boards, parity)
    shutil.copyfile(HERE/"Checkerboards.mtl", folder/"Checkerboards.mtl")
    # Keep the reference camera, light, material and receiver identical to
    # the original. Only the environment path changes in this directory.
    env = Path(os.path.relpath(HERE.parent/"EnvMap/White.exr", folder)).as_posix()
    script = (HERE/"Checkerboards.pyscene").read_text(encoding="utf8")
    script = script.replace("../EnvMap/White.exr", env)
    (folder/"Crossed.pyscene").write_text('"""Two intersecting checkerboards."""\n' +
                                          script.split("\n", 1)[1], encoding="utf8")


def bake(root, boards, args):
    from FitJoint import run
    from FitVisibility import train
    from RefineGPIS import refine
    for size in args.grid:
        for case, parity in CASES.items():
            work = root/case/"gpis"/str(size)
            print("Fitting", work, flush=True)
            prepare(work, size, 192 if size <= 16 else 96, boards, parity)
            train(argparse.Namespace(work=work, output=work/"fit", chords="chords.f32",
                                     batch=512 if size <= 16 else 1024, steps=256,
                                     pairs=4, epochs=6, validation=262144))
            refine(work)
            run(size, argparse.Namespace(beams=None, epochs=5), work.parent, boards, parity)
            publish(work, VARIANTS)


def mesh_views(app, folder, args):
    from RenderPT import f, path_tracer, filtered_reference, save
    name = folder.name
    graph = path_tracer(app.create_render_graph("PT-"+name), low_res=True)
    app.render_graph = graph
    cam = app.scene.camera
    cam.aspectRatio = 1.
    for size in args.size:
        filtered_reference(app, graph, size, args.samples, folder/"pt", tent=True)
    # Extra views reveal the intersection that is unresolved on the tiny test images.
    n = 512
    app.resize_frame_buffer(n, n)
    cam.frameHeight = 24.
    cam.aspectRatio = 1.
    for view in ("overview", "side"):
        if view == "side":
            target = np.array([0., 1.1, 0.])
            cam.position = f.float3(*(target + ROTATION.T @ [2.75, 3., 1.3]))
            cam.target = f.float3(*target)
        graph = path_tracer(app.create_render_graph("PT-"+name+"-"+view))
        app.render_graph = graph
        app.frame()
        graph.get_pass("Accumulate").reset()
        for _ in range(min(128, args.samples)):
            app.frame()
        rgba = graph.get_output("Accumulate.output").to_numpy().reshape(n, n, 4)
        save(folder/(view+".png"), rgba[..., :3])
    (folder/"pt"/"settings.json").write_text(json.dumps(dict(spp=args.samples, sizes=args.size)))


def render(root, args):
    from RenderPT import f
    from RenderGPIS import configure_camera, render as capture
    app = f.Testbed(width=16, height=16, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    for case in CASES:
        folder = root/case
        app.load_scene(folder/"Crossed.pyscene", build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
        if app.scene.stats["instancedTriangleCount"] != 2050:
            raise RuntimeError("Expected 2048 checkerboard triangles and a two-triangle receiver.")
        if args.stage == "reference":
            mesh_views(app, folder, args)
            continue
        configure_camera(app.scene.camera)
        for grid in args.grid:
            work = folder/"gpis"/str(grid)
            for size in args.size:
                dest = work/str(size)
                dest.mkdir(parents=True, exist_ok=True)
                app.resize_frame_buffer(size, size)
                for name in ("pt.png", "pt.npy", "pt-first.npy"):
                    shutil.copyfile(folder/"pt"/str(size)/name, dest/name)
                for variant in VARIANTS:
                    for steps in (None, 16):
                        capture(app, work, variant, size, args.samples, False, steps, output=dest)
                (dest/"settings.json").write_text(json.dumps(dict(spp=args.samples, grid=grid, size=size)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["all", "scene", "bake", "reference", "render", "report"], default="all")
    p.add_argument("--angle", type=float, default=10.)
    p.add_argument("--grid", type=int, nargs="+", default=[16, 32])
    p.add_argument("--size", type=int, nargs="+", default=[16, 64])
    p.add_argument("--samples", type=int, default=1024)
    args = p.parse_args()
    if min(args.grid) < 8 or min(args.size) < 8 or args.samples < 1:
        p.error("Use at least 8 cells and pixels per edge, and positive spp.")
    boards = crossed_boards(args.angle)
    root = OUT.parent/f"crossed{args.angle:g}"
    if args.stage == "all":
        # Do not load CUDA PyTorch and the Falcor Python extension in the same process.
        for stage in ("scene", "bake", "reference", "render", "report"):
            subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--stage", stage], check=True)
    elif args.stage == "scene":
        for case, parity in CASES.items():
            scene(root/case, boards, parity)
        (root/"layout.json").write_text(json.dumps(dict(angle=args.angle, boards=boards, parity=CASES), indent=2))
    elif args.stage == "bake":
        bake(root, boards, args)
    elif args.stage == "report":
        subprocess.run([sys.executable, "-B", HERE/"CompareCrossed.py", "--angle", str(args.angle),
                        "--grid", *map(str, args.grid), "--size", *map(str, args.size)], check=True)
    else:
        render(root, args)


if __name__ == "__main__":
    main()
