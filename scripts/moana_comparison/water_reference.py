"""Render Moana views using only the Falcor coastal meshes and the source ocean.

Build the CPU reference with build_reference.py --batch --water. Run this script
once with --legacy and once without to compare the original and enhanced water.
The legacy run uses the original --batch executable when available.
Unlike the full-island native_reference.py, these tests omit all vegetation.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import native_reference as native


SCENE = native.REPO / "resource/comparison_bakes/Moana/mountain-instances/scene-m1.json"
EXE = native.REPO / "build/moana-water-pbrt/moana-pbrt.exe"
OUT = native.REPO / "captures/moana-water-d/pbrt-coast"
VIEWS = ("forest", "frame90")


def write_entries(out):
    """Use Falcor's exact meshes and diffuse colors without importing the scatter instances."""
    scene = json.loads(SCENE.read_text(encoding="utf-8-sig"))
    ocean = Path(scene["ocean"]["directory"])
    if len(scene["coast"]) != 7 or not ocean.samefile(native.PBRT / "osOcean"):
        raise ValueError(f"Expected the seven M1 terrain meshes and the original osOcean in {SCENE}")
    geometry = ["WorldBegin"]
    for surface in scene["coast"]:
        mesh = Path(surface["file"]).resolve(strict=True).as_posix()
        color = " ".join(map(str, surface["albedo"]))
        geometry.extend([
            "AttributeBegin",
            f'Material "diffuse" "rgb reflectance" [ {color} ]',
            f'Shape "plymesh" "string filename" [ "{mesh}" ]',
            "AttributeEnd",
        ])
    terrain = out / "terrain.pbrt"
    terrain.write_text("\n".join(geometry) + "\n", encoding="utf-8")
    # The CPU adapter identifies water by the entry's parent directory name.
    water = (native.ROOT / "grids/osOcean/source.pbrt").resolve(strict=True)
    entries = out / "entries.txt"
    entries.write_text(f"{terrain}\n{water}\n", encoding="utf-8")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", choices=(*VIEWS, "overhead"), default=VIEWS)
    parser.add_argument("--legacy", action="store_true", help="Render the original dielectric with IOR 1.1")
    parser.add_argument("--distance", type=float, default=100, help="Absorption reference distance in scene units")
    parser.add_argument("--spp", type=int, default=64, help="Samples per pixel for coastal water checks (default 64)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT, help="Root directory for the separate render variants")
    parser.add_argument("--prepare-only", action="store_true", help="Write the PBRT inputs without starting a render")
    args = parser.parse_args()
    if len(set(args.views)) != len(args.views):
        parser.error("Each camera should appear once")
    if args.spp < 1 or args.threads < 1:
        parser.error("Use positive sample and thread counts")
    if not math.isfinite(args.distance) or args.distance <= 0:
        parser.error("The reference distance must be positive and finite")

    tag = "legacy" if args.legacy else f"D{args.distance:g}"
    out = args.out.resolve() / f"{tag}-{args.spp}spp"
    out.mkdir(exist_ok=True, parents=True)
    entries = write_entries(out)
    inputs = []
    for view in args.views:
        header = out / f"{view}.pbrt"
        header.write_text(native.camera(view, args.spp, header.with_suffix(".exr")), encoding="utf-8")
        inputs.append(header)
    print(out, flush=True)
    if args.prepare_only:
        return

    exe = native.EXE if args.legacy and native.EXE.is_file() else EXE
    bins = [Path("E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin"),
            native.REPO / "LargeSceneVoxelization/build/Release"]
    env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=str(native.PBRT),
               PATH=os.pathsep.join([*map(str, bins), os.environ["PATH"]]))
    env["MOANA_WATER_D"] = "0" if args.legacy else "1"
    env["MOANA_WATER_DISTANCE"] = str(args.distance)
    log = out / ("run.log" if tuple(args.views) == VIEWS else "run-" + "-".join(args.views) + ".log")
    with log.open("wb") as stream:
        subprocess.run([exe, "--render-coord-sys", "world", "--nthreads", str(args.threads), *inputs],
                       env=env, cwd=out, stdout=stream, stderr=subprocess.STDOUT, check=True)
    text = log.read_text(errors="replace")
    eta = 1.1 if args.legacy else 1.333
    if (text.count("Cumulative prototypes") != 2 or text.count("placed triangles 476964") != 1
            or text.count("placed triangles 16069228") != 1 or text.count("Moana water D:") != int(not args.legacy)
            or (not args.legacy and text.count("Moana water D stitched vertex pairs: 1681") != 1)
            or text.count(f"PBRT water dielectric eta={eta}") != 1
            or text.count("Reusing world-space Moana aggregate") != len(inputs) - 1):
        raise RuntimeError(f"Unexpected coastal geometry or water mode, check {log}")
    for header in inputs:
        native.preview(header.with_suffix(".exr"), args.spp)


if __name__ == "__main__":
    main()
