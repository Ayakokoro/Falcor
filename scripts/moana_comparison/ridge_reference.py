"""Render the Mountain B ridge with and without the original xgLowGrowth layer.

First run build_reference.py --ridge. The resulting PBRT headers describe the
camera, native skydome and six quads. The geometry comes from the project CPU
adapter and the separate Embree B-spline path, not the stock PBRT parser.
Use --colors or MOANA_RIDGE_COLORS for the optional linear RGP1 terrain atlas.
Add --height-blend to fade from gray at Y=100 to the atlas at Y=1000.
For --water-d first build with build_reference.py --ridge --water. This adds
the original osOcean boundary and the isCoastline seabed used in Falcor.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

from native_reference import REPO, ROOT, PBRT, VIEWS, WIDTH, HEIGHT, camera, preview


PLAN = REPO / "captures/moana-coast-flight/inland/camera-plan.json"
WORK = REPO / "build/moana-ridge-pbrt"


def validate():
    group = "isMountainB/xgLowGrowth/isMountainB_xgLowGrowth.pbrt"
    source = (PBRT / "isMountainB/isMountainB.pbrt").read_text(encoding="utf-8-sig")
    active = re.sub(r"#[^\n]*", "", source)
    if group in active or 'Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ] ObjectInstance "isMountainB"' not in " ".join(active.split()):
        raise ValueError("Expected Mountain B at identity with xgLowGrowth disabled")
    materials = (PBRT / "materials.pbrt").read_text(encoding="utf-8-sig")
    if not re.search(r'MakeNamedMaterial\s+"loGrowth"\s+"rgb reflectance"\s+\[\s*0\.13\s+0\.25\s+0\.07\s*\]\s+"string type"\s+\[\s*"diffuse"\s*\]', re.sub(r"#[^\n]*", "", materials)):
        raise ValueError("loGrowth material differs from the CPU reference")
    return (PBRT / group).resolve(strict=True)


def write_entries(output, water_d):
    entry = (ROOT / "grids/isMountainB/source.pbrt").resolve(strict=True)
    paths = [entry]
    if water_d:
        # Only the first isCoastline PLY is the hybrid scene's seabed.
        ply = (PBRT / "isCoastline/isCoastline_geometry_00001.ply").resolve(strict=True)
        seabed = output / "seabed.pbrt"
        seabed.write_text(f'''WorldBegin
AttributeBegin
    Material "diffuse" "rgb reflectance" [ 0.59 0.59 0.61 ]
    Shape "plymesh" "string filename" [ "{ply.as_posix()}" ]
AttributeEnd
''', encoding="utf-8")
        ocean = (ROOT / "grids/osOcean/source.pbrt").resolve(strict=True)
        paths = [seabed, entry, ocean]
    entries = output / ("pbrt-entries-water-d.txt" if water_d else "pbrt-entries.txt")
    entries.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    return entries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, default=PLAN, help="Camera plan JSON (default: inland)")
    ap.add_argument("--frame", type=int, default=396)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--variant", choices=("both", "baseline", "growth"), default="both")
    ap.add_argument("--colors", type=Path, default=os.getenv("MOANA_RIDGE_COLORS") or None)
    ap.add_argument("--height-blend", action="store_true", help="Blend the Mountain B atlas by world height")
    ap.add_argument("--water-d", action="store_true", help="Include the coastline seabed and water D at the plan's absorption distance")
    ap.add_argument("--output", type=Path, help="Output directory (default: ridge-restored/pbrt beside the plan)")
    args = ap.parse_args()
    if args.height_blend and not args.colors:
        ap.error("--height-blend requires --colors or MOANA_RIDGE_COLORS")
    plan_path = args.plan.resolve(strict=True)
    plan = json.loads(plan_path.read_bytes())
    if "resolution" in plan and plan["resolution"] != [WIDTH, HEIGHT]:
        ap.error(f"The PBRT camera requires a {WIDTH} x {HEIGHT} plan")
    if not 0 <= args.frame < len(plan["frames"]) or args.spp < 1 or args.threads < 1:
        ap.error("Unsupported frame, sampler or thread count")
    if args.water_d:
        distance = plan.get("waterDistance")
        if type(distance) not in (int, float) or not math.isfinite(distance) or distance <= 0:
            ap.error("Expected a positive finite waterDistance in the camera plan")
    growth = validate()
    exe = ((WORK / "water" if args.water_d else WORK) / "moana-pbrt.exe").resolve(strict=True)
    output = (args.output or plan_path.parent / "ridge-restored/pbrt").resolve()
    output.mkdir(exist_ok=True, parents=True)
    entries = write_entries(output, args.water_d)
    p = plan["frames"][args.frame]
    VIEWS["inland"] = (p["position"], p["target"], p["up"], p["frameHeight"], p["focalLength"])
    paths = [Path("E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin"), REPO / "LargeSceneVoxelization/build/Release"]
    env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=str(PBRT),
               MOANA_RIDGE_DEVICE=f"threads={args.threads}", PATH=os.pathsep.join([*map(str, paths), os.environ["PATH"]]))
    env.pop("MOANA_RIDGE_COLORS", None)
    env.pop("MOANA_RIDGE_HEIGHT_BLEND", None)
    suffix = ""
    if args.colors:
        colors = args.colors.resolve(strict=True)
        with colors.open("rb") as handle:
            header = handle.read(16)
        if len(header) != 16:
            ap.error("Incomplete Mountain B atlas header")
        magic, count, side, channels = struct.unpack("<4I", header)
        if (magic != 0x31504752 or count != 72010 or side not in (1, 2, 4, 8, 16) or channels != 3
                or colors.stat().st_size != 16 + 12 * count * side * side):
            ap.error("Invalid Mountain B color atlas header or size")
        env["MOANA_RIDGE_COLORS"] = str(colors)
        suffix = "-colors"
        if args.height_blend:
            env["MOANA_RIDGE_HEIGHT_BLEND"] = "1"
            suffix += "-height-blend"
    if args.water_d:
        env.update(MOANA_WATER_D="1", MOANA_WATER_DISTANCE=str(distance))
        suffix += f"-water-d{distance:g}"
    for variant in (("growth", "baseline") if args.variant == "both" else (args.variant,)):
        env.pop("MOANA_RIDGE_GROWTH", None)
        if variant == "growth":
            env["MOANA_RIDGE_GROWTH"] = str(growth)
        header = output / f"mountainB-{variant}-{args.frame}-{args.spp}{suffix}.pbrt"
        image = header.with_suffix(".exr")
        log = header.with_suffix(".log")
        header.write_text(camera("inland", args.spp, image), encoding="utf-8")
        print(f"Rendering {header.name}", flush=True)
        with log.open("wb") as stream:
            subprocess.run([exe, "--render-coord-sys", "world", "--nthreads", str(args.threads), header],
                           cwd=output, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
        body = log.read_text(errors="replace")
        if args.water_d and ("placed triangles 57700\n" not in body or
                             "Moana water D stitched vertex pairs: 1681" not in body or
                             "PBRT water dielectric eta=1.333" not in body):
            raise RuntimeError(f"Unexpected coastline or water in {log}")
        if (body.count("Cumulative prototypes") != (3 if args.water_d else 1) or
                body.count("Moana water D:") != int(args.water_d) or
                body.count("Mountain B atlas 72010 quads") != int(bool(args.colors)) or
                body.count("Mountain B height blend:") != int(args.height_blend) or
                body.count("xgLowGrowth curves 5183086 segments 20732344") != int(variant == "growth")):
            raise RuntimeError(f"Unexpected geometry in {log}")
        preview(image, args.spp)


if __name__ == "__main__":
    main()
