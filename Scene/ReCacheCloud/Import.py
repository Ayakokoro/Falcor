"""Convert the original bounded-gpis cloud2 scene using only CPU OpenVDB.

Run python -B Scene/ReCacheCloud/Import.py after configuring Falcor's VS2022
build. The converted field, environment and camera live in build/ReCacheCloud.
Use Lambert, no ground or directional light, and unit scene environment scale.
"""

import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "sparse-conv-gpis-tungsten/bounded-gpis/data/example-scenes/gpis-cloud"
OUT = ROOT / "build/ReCacheCloud"


def prepare_scene(source, output):
    source = source.resolve(strict=True)
    data = json.loads((source / "cloud2.json").read_text(encoding="utf8"))
    medium = data["media"][0]
    gp = medium["gaussian_process"]
    cov = gp["covariance"]
    mean = gp["mean"]
    box = medium["processBox"]["transform"]
    # This is a fixed asset converter. Refuse to silently apply its hardcoded
    # grid transform and ramps to an edited or unrelated file.
    if not (
        box["position"] == [0, 1.5, 0] and box["scale"] == [5, 3, 3] and
        box["rotation"] == [0, 0, 0] and
        medium["phase_function"]["bsdf"] == {"albedo": .7, "type": "lambert"} and
        mean["scale"] == .1 and mean["grid"]["density_name"] == "ls_cloud" and
        mean["grid"]["transform"] == {"position": [0, 1, 0], "scale": .1} and
        mean["grid"]["request_sdf"] and not mean["grid"]["normalize_size"] and
        mean["grid"]["interpolate"] == "quadratic" and
        cov["type"] == "svls_squared_exponential" and cov["aniso"] == [1, 1, 1] and
        cov["sigma"] == dict(type="noise", noise="bottom_top", min=.03, max=.1, start=1, end=2) and
        cov["ls"] == dict(type="noise", noise="bottom_top", min=.1, max=1, start=1, end=1.5)
    ):
        raise ValueError("Expected the original Chen et al. cloud2.json settings.")
    sky = next(p for p in data["primitives"] if p["type"] == "infinite_sphere")
    env = source / sky["emission"]
    if not env.is_file():
        # The local distribution supplies the original 4K image as EXR.
        env = env.with_suffix(".exr")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(env, output / env.name)
    yaw = -90. - sky["transform"]["rotation"][1]
    camera = data["camera"]
    pose = camera["transform"]
    width, height = camera["resolution"]
    scene = f'''"""Camera and environment for ReCacheCloud.gpis."""
import math

sky = EnvMap({env.name!r})
sky.rotation = float3(0, {yaw:.8g}, 0)
sky.intensity = {float(sky.get('scale', 1))}
sceneBuilder.envMap = sky

camera = Camera()
camera.position = float3{tuple(pose["position"])}
camera.target = float3{tuple(pose["look_at"])}
camera.up = float3{tuple(pose["up"])}
camera.aspectRatio = {width / height}
camera.frameWidth = 36.0
camera.focalLength = 18.0 / math.tan(math.radians({camera["fov"]} / 2))
sceneBuilder.addCamera(camera)
'''
    (output / "ReCacheCloud.pyscene").write_text(scene, encoding="utf8")
    return (source / mean["grid"]["file"]).resolve(strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--rebuild", action="store_true", help="Recompute the wide signed distance field.")
    args = parser.parse_args()
    detail = prepare_scene(args.source, OUT)
    compiler = runpy.run_path(str(ROOT / "Scene/TungstenGPIS/Bake.py"))
    cpp = Path(__file__).resolve().with_name("Cloud.cpp")
    exe = compiler["compile_baker"](OUT, str(cpp), "Cloud.exe")
    env = os.environ.copy()
    env["PATH"] = str(compiler["BUILD"] / "bin/Release") + os.pathsep + env["PATH"]
    wide = OUT / "cloud2-wide-40.vdb"
    rebuild = args.rebuild or not wide.exists() or wide.stat().st_mtime < max(detail.stat().st_mtime, cpp.stat().st_mtime)
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        staged = Path(temp) / "ReCacheCloud.gpis"
        aux = Path(temp) / wide.name if rebuild else wide
        subprocess.run([exe, detail, aux, staged, "rebuild" if rebuild else "reuse", "40"],
                       env=env, cwd=OUT, check=True)
        if rebuild:
            aux.replace(wide)
        staged.replace(OUT / staged.name)
    print("Converted cloud2 into", OUT)


if __name__ == "__main__":
    main()
