"""Reproduce the M1 six-shrub directional PBRT references (CPU, direct)."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
import numpy as np

SCRIPT = Path(__file__).resolve().parent
HERE = SCRIPT if SCRIPT.name == 'light' else SCRIPT.parents[2]/'captures/moana-joint/light'
HERE.mkdir(parents=True, exist_ok=True)
REPO = HERE.parents[2]
ORIGINAL = REPO / "captures/moana-shrub-512"
CASES = ("front", "side", "back")


def directions():
    # All the vectors point away from a surface. The near and far groups of
    # three bushes straddle the chosen point between the two measured patches.
    def unit(x):
        return x / np.linalg.norm(x)
    eye = np.array([-230611.752, 302696.22, 207282.57])
    center = np.array([1984., 20., -99.])
    view = unit(eye - center)
    horizontal = unit(np.cross([0.,1.,0.], view))
    upward = unit(np.cross(view, horizontal))
    # 120 degrees is on the opposite side with the sun still above the ground.
    vectors = np.array([view, view, unit(horizontal + 0.4 * upward),
                        -0.5 * view + np.sqrt(0.75) * upward], dtype="<f4")
    np.testing.assert_allclose(vectors[1:] @ vectors[0], [1, 0, -0.5], atol=1e-6)
    return vectors


def header(path):
    data = path.read_bytes()
    assert data[:4] == b"\x76\x2f\x31\x01"
    attrs = {}
    i = 8
    while data[i]:
        key, kind, _ = data[i:].split(b"\x00", 2)
        i += len(key) + len(kind) + 2
        n = struct.unpack_from("<I", data, i)[0]
        i += 4
        attrs[key] = data[i:i+n]
        i += n
    return attrs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    vectors = directions()
    vectors.tofile(HERE.parent / "lights.f32")
    meta = dict(view=vectors[0].tolist(), intensity=float(np.pi),
                note="Unit vectors from surface to light in world space, D65, no sky",
                angles_deg=dict(zip(CASES, (0, 90, 120))),
                directions={k: d.tolist() for k, d in zip(CASES, vectors[1:])})
    (HERE / "lights.json").write_text(json.dumps(meta, indent=2) + "\n")
    original = (ORIGINAL / "cluster-pb-normal.pbrt").read_text(encoding="utf-8")
    scene = original.split("WorldBegin", 1)[0] + "WorldBegin\n"
    entries = ORIGINAL / "cluster-entries-normal.txt"
    root = json.loads((ORIGINAL / "cluster-cmd.json").read_text(encoding="utf-8"))[3]
    dlls = ["E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin",
            str(REPO / "LargeSceneVoxelization/build/Release")]
    env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=root,
               PATH=os.pathsep.join([*dlls, os.environ["PATH"]]))
    exe = REPO / "build/moana-batch-pbrt/moana-pbrt.exe"
    prior = header(ORIGINAL / "cluster-pb-normal.exr")
    timing = {}
    for label, d in zip(CASES, vectors[1:]):
        path = HERE / ("pbrt-" + label + ".pbrt")
        out = path.with_suffix(".exr")
        light = ('LightSource "distant"\n    "point3 from" [ ' +
                 " ".join(format(x, ".9g") for x in d) +
                 ' ]\n    "point3 to" [ 0 0 0 ]\n    "float scale" [ 3.141592653589793 ]\n')
        path.write_text(re.sub(r'"string filename" \[ "[^"]+" \]',
                               '"string filename" [ "' + out.as_posix() + '" ]',
                               scene) + light, encoding="utf-8")
        if args.prepare_only:
            continue
        cmd = [str(exe), "--render-coord-sys", "world", "--nthreads", str(args.threads), str(path)]
        t0 = time.perf_counter()
        log = path.with_suffix(".log")
        with log.open("wb") as file:
            subprocess.run(cmd, cwd=HERE, stdout=file, stderr=subprocess.STDOUT, env=env, check=True)
        wall = time.perf_counter() - t0
        assert "placed triangles 91528332" in log.read_text(errors="replace")
        info = header(out)
        for key in [b"dataWindow", b"displayWindow", b"worldToCamera", b"worldToNDC", b"samplesPerPixel"]:
            assert info[key] == prior[key], key
        assert struct.unpack("<i", info[b"samplesPerPixel"]) == (512,)
        timing[label] = dict(render_s=struct.unpack("<f", info[b"renderTimeSeconds"])[0],
                             wall_s=wall, threads=args.threads, command=cmd)
        print(label, timing[label], flush=True)
        (HERE / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    main()
