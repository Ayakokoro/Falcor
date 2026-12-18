"""Render PBRT direct lighting for the whole-island open_native.py cameras.

Build with build_reference.py --batch, adding --water for --water-d renders.
Each input file describes a camera and lights. The CPU aggregate reads the
same source meshes as the voxel baker.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import OpenEXR
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
DEFAULT_PBRT = ROOT / "island/island/pbrt-v4"
if not (DEFAULT_PBRT / "island.pbrt").is_file():
    DEFAULT_PBRT = Path("E:/syc/island/island/pbrt-v4")
PBRT = Path(os.getenv("MOANA_PBRT", DEFAULT_PBRT)).resolve()
OUT = REPO / "captures/moana-native-lighting"
EXE = REPO / "build/moana-batch-pbrt/moana-pbrt.exe"
WIDTH, HEIGHT = 1280, 540
# Same pinhole cameras and horizontal field of view as native.pyscene.
VIEWS = {
    "frame90": ((-1139.0159, 23.286734, 1479.7947), (244.81433, 238.80714, 560.3801),
                (-0.107149, 0.991691, 0.07119), 18, 30.7349186),
    "forest": ((-230611.752, 302696.22, 207282.57), (2020, 400, -2180), (0, 1, 0), 24, 2100),
    "overhead": ((3800, 435000, 2050), (3800, 0, 2050), (0.743, 0, -0.669), 24, 2100),
    "island": ((-1740936.756, 910500.335, -200221.913), (16500, 10900, -31000), (0, 1, 0), 24, 1200),
}


def lights():
    source = (PBRT / "island.pbrt").read_text(encoding="utf-8").split("WorldBegin", 1)[1]
    selected = json.loads((ROOT / "hybrid/native_lights.json").read_text(encoding="utf-8"))
    blocks = dict(re.findall(r"# quad light w/ simple triangle mesh:\s*(\w+)\s+(AttributeBegin.*?AttributeEnd)",
                             source, re.S))
    sky = re.search(r"# skydome:.*?\n\s*(AttributeBegin.*?AttributeEnd)", source, re.S)[1]
    filename = re.search(r'"string filename"\s*\[\s*"([^"]+)"', sky)[1]
    header = [sky.replace(filename, (PBRT / filename).resolve(strict=True).as_posix())]
    for name in selected:
        block = blocks[name]
        if '"float alpha" [ 0 ]' not in block or 'AreaLightSource "diffuse"' not in block:
            raise ValueError(f"Expected an invisible diffuse emitter for {name}")
        header.append(f"# {name}\n{block}")
    return "\n\n".join(header)


def geometry():
    scene = json.loads((ROOT / "hybrid/scene-hybrid.json").read_text(encoding="utf-8-sig"))
    names = [Path(item["file"]).stem for item in scene["prototypes"]]
    # Older manifests still point at the drive where the island was first baked.
    ocean = Path(scene["ocean"]["directory"])
    if not ocean.exists() and ocean.name == "osOcean":
        ocean = PBRT / "osOcean"
    if len(set(names)) != 19 or not ocean.samefile(PBRT / "osOcean"):
        raise ValueError("Expected the full island and the original ocean")
    first = ["isIronwoodA1", "isIronwoodB", "isPalmRig", "isPandanusA", "isCoral", "osOcean", "isMountainB"]
    last = ["isDunesB", "isBeach"]
    order = first + [n for n in names if n not in first + last] + last
    if sorted(order) != sorted(names + ["osOcean"]):
        raise ValueError("Unexpected Moana component list")
    return "".join(str((ROOT / "grids" / n / "source.pbrt").resolve(strict=True)) + "\n" for n in order)


def camera(view, spp, target):
    eye, look, up, height, focal = VIEWS[view]
    aspect = WIDTH / HEIGHT
    fov = math.degrees(2 * math.atan(height * aspect / (2 * focal)))
    return f'''# Project PBRT CPU header. Geometry comes from MOANA_ENTRIES.
Scale -1 1 1
Film "rgb"
    "string filename" [ "{target.as_posix()}" ]
    "integer xresolution" [ {WIDTH} ] "integer yresolution" [ {HEIGHT} ]
    "bool savefp16" [ false ]
LookAt {" ".join(map(str, eye + look + up))}
Camera "perspective"
    "float fov" [ {fov} ]
    "float screenwindow" [ -1 1 {-1/aspect} {1/aspect} ]
    "float frameaspectratio" [ {aspect} ]
    "float lensradius" [ 0 ]
PixelFilter "box"
Sampler "zsobol" "integer pixelsamples" [ {spp} ]
# One diffuse surface. The project integrator handles specular water separately.
Integrator "path" "integer maxdepth" [ 1 ]
WorldBegin
{lights()}
'''


def preview(target, spp):
    image = OpenEXR.File(str(target))
    if image.header().get("samplesPerPixel") != spp:
        raise ValueError(f"Incomplete render, expected {spp} samples per pixel in {target}")
    pixels = image.channels()["RGB"].pixels
    if pixels.shape != (HEIGHT, WIDTH, 3) or not np.isfinite(pixels).all() or np.ptp(pixels) < 0.01:
        raise ValueError(f"Invalid image {target}")
    # Match the 0 EV linear Falcor preview and the sRGB display transfer.
    x = np.clip(pixels, 0, 1)
    rgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1/2.4) - 0.055)
    Image.fromarray(np.rint(255 * rgb).astype(np.uint8)).save(target.with_suffix(".png"))
    print(target, "mean Y", float((pixels @ [0.2126, 0.7152, 0.0722]).mean()), flush=True)


def publish_comparison():
    """Publish the slider once both 1024 spp pairs are complete."""
    views = ("frame90", "forest")
    files = [stem for view in views for stem in (f"pbrt-{view}-1024", f"{view}-lambert-1024")]
    if not all((OUT / f"{stem}.{ext}").is_file() for stem in files for ext in ("exr", "png")):
        return
    page = (HERE / "direct.html").read_text(encoding="utf-8")
    if not all((OUT / f"{view}-1024.{ext}").is_file() for view in views for ext in ("exr", "png")):
        page = re.sub(r'\s*<option value="original">[^<]*</option>', "", page)
    (OUT / "direct.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", choices=VIEWS, nargs="+", default=["frame90", "forest"])
    parser.add_argument("--spp", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=30)
    parser.add_argument("--water-d", action="store_true", help="Use the custom dielectric and water absorption")
    parser.add_argument("--distance", type=float, default=100, help="Water D reference length in Moana units")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.views)) != len(args.views):
        parser.error("Each camera should appear once")
    if args.spp < 1 or args.threads < 1:
        parser.error("Use positive sample and thread counts")
    if not math.isfinite(args.distance) or args.distance <= 0:
        parser.error("The water reference distance must be positive and finite")
    out = REPO / "captures/moana-water-d/pbrt-island" / f"D{args.distance:g}" if args.water_d else OUT
    exe = REPO / "build/moana-water-pbrt/moana-pbrt.exe" if args.water_d else EXE
    out.mkdir(exist_ok=True, parents=True)
    entries = out / "pbrt-entries.txt"
    entries.write_text(geometry(), encoding="utf-8")
    inputs = []
    for view in args.views:
        header = out / f"pbrt-{view}-{args.spp}.pbrt"
        header.write_text(camera(view, args.spp, header.with_suffix(".exr")), encoding="utf-8")
        inputs.append(header)
    if args.prepare_only:
        return
    dirs = [Path("E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin"), REPO / "LargeSceneVoxelization/build/Release"]
    env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=str(PBRT),
               PATH=os.pathsep.join([*map(str, dirs), os.environ["PATH"]]))
    if args.water_d:
        env.update(MOANA_WATER_D="1", MOANA_WATER_DISTANCE=str(args.distance))
    log = out / f"pbrt-{'-'.join(args.views)}-{args.spp}.log"
    with log.open("wb") as output:
        subprocess.run([exe, "--render-coord-sys", "world", "--nthreads", str(args.threads),
                        "--write-partial-images", *inputs], cwd=out, stdout=output,
                       stderr=subprocess.STDOUT, env=env, check=True)
    text = log.read_text(errors="replace")
    eta = 1.333 if args.water_d else 1.1
    if (text.count("Cumulative prototypes") != 20 or text.count(f"PBRT water dielectric eta={eta}") != 1
            or text.count("Moana water D:") != int(args.water_d)
            or text.count("Reusing world-space Moana aggregate") != len(inputs) - 1):
        raise RuntimeError(f"Unexpected geometry, check {log}")
    for header in inputs:
        preview(header.with_suffix(".exr"), args.spp)
    if args.spp == 1024 and not args.water_d:
        publish_comparison()


if __name__ == "__main__":
    main()
