"""CPU-only joint visibility experiment. Run in a VS 2022 x64 developer prompt.

python LargeSceneVoxelization/scripts/joint_bvh.py build bake pack verify

Requires the existing CMake build dependencies and Embree 3. Set EMBREE_HOME
to the installation prefix. The regular baker and render data are untouched.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

src = Path(__file__).resolve().parents[1]
repo = src.parent
out = repo / "captures/moana-joint/bake"
work = out / "build"
embree = Path(os.getenv("EMBREE_HOME", r"E:\syc\dyagn\build\vcpkg_installed\x64-windows"))


def build(work=work, experiment="LSV_JOINT_BVH", binary="JointBake.exe", *, extra_defines=()):
    work.mkdir(parents=True, exist_ok=True)
    deps = src / "build/_deps"
    inc = [src, deps / "glm-src", deps / "stb-src", repo / "external/fmt/include",
           deps / "assimp-src/include", deps / "assimp-build/include", embree / "include"]
    flags = "/nologo /W3 /EHsc /std:c++20 /MD /GL /arch:AVX2 /O2 /Ob2 /fp:fast /DNDEBUG /DWIN32 " \
            f"/D_WINDOWS /DFMT_SHARED /DLSV_HAS_SLANG=0 /D{experiment}=1 /MP4 /c"
    libs = [deps / "fmt-build/Release/fmt.lib", deps / "assimp-build/lib/Release/assimp-vc143-mt.lib",
            deps / "assimp-build/contrib/zlib/Release/zlibstatic.lib", embree / "lib/embree3.lib"]
    units = ["main", "PbrtSceneLoader", "VoxelizationCore"]
    with (work / "compile.log").open("wb") as log:
        subprocess.run(["cl.exe", *flags.split(), *["/D" + d for d in extra_defines], *["/I" + str(p) for p in inc],
                        *[src / (u + ".cpp") for u in units]], cwd=work, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
        subprocess.run(["link.exe", "/NOLOGO", "/LTCG", f"/out:{binary}", *[u + ".obj" for u in units],
                        *libs, "user32.lib", "advapi32.lib", "shell32.lib", "ole32.lib", "oleaut32.lib",
                        "uuid.lib", "gdi32.lib", "comdlg32.lib", "winspool.lib"],
                       cwd=work, check=True, stdout=log, stderr=subprocess.STDOUT)
    for lib in [src / "build/Release/assimp-vc143-mt.dll", embree / "bin/embree3.dll", embree / "bin/tbb12.dll"]:
        shutil.copy2(lib, work / lib.name)


def bake():
    args = json.loads((repo / "captures/moana-shrub-512/cluster-cmd.json").read_text(encoding="utf-8-sig"))
    args[0] = str(work / "JointBake.exe")
    # Regular checkpoint records omit the reference samples. Never restore
    # them on a new run, even when the grid is unchanged and only lights vary.
    index = args.index("--tile-checkpoints")
    del args[index:index+2]
    for opt, subdir in [("--tmp-dir", "scratch"), ("-o", "cluster.bin")]:
        args[args.index(opt) + 1] = str(out / subdir)
    (out / "nodes").mkdir(parents=True, exist_ok=True)
    (out / "command.json").write_text(json.dumps(args, indent=2), encoding="utf8")
    shutil.copy2(out.parent / "lights.f32", out / "lights.f32")
    start = time.perf_counter()
    with (out / "bake.log").open("wb") as log:
        subprocess.run(args, cwd=repo, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, LSV_JOINT_DIRECTORY=str(out)))
    (out / "elapsed.txt").write_text(str(time.perf_counter() - start))


def pack():
    path = out / "cluster.bin.vmat"
    nodes = int(np.fromfile(out / "cluster.bin.vbm", "<u4", count=7)[6])
    directory = np.fromfile(path, "<u4", offset=80, count=nodes*3).reshape(-1, 3)
    n = 0
    with (out / "samples.bin").open("wb") as samples, (out / "eval.bin").open("wb") as evaluation:
        for idx, (start, mask, _) in enumerate(directory):
            assert start == n
            if not mask:
                continue
            with (out / "nodes" / f"{idx}.raw").open("rb") as f:
                assert int.from_bytes(f.read(4), "little") == mask
                for _ in range(int(mask).bit_count()):
                    samples.write(f.read(128*52))
                    evaluation.write(f.read(128))
                    n += 1
                assert not f.read(1)
    assert path.stat().st_size == 80 + 12*nodes + n*44
    assert (out / "samples.bin").stat().st_size == n*128*52
    assert (out / "eval.bin").stat().st_size == n*128
    print(nodes, "nodes,", n, "lobes,", n*128, "points")


def verify():
    """Check all rows. Statistics pool area samples equally across lobes.

    For each direction the projection weight is max(0, geometricNormal·v).
    These summaries describe the sample set, not any rendered pixel.
    """
    dirs = np.fromfile(out / "directions.f32", "<f4").reshape(5, 64, 3).astype(np.float64)
    angles = np.degrees(np.arccos(np.clip((dirs[:1]*dirs[1:]).sum(-1), -1, 1)))
    assert np.max(np.abs(angles - np.array([2, 5, 10, 20])[:, None])) < .001
    dtype = np.dtype([("n", "<f4", 3), ("m", "<u8", 5)])
    points = np.memmap(out / "samples.bin", dtype=dtype, mode="r").reshape(-1, 128)
    assert np.max(np.abs(np.linalg.norm(points["n"], axis=-1) - 1)) < 1e-5
    assert not (points["m"][:, :, 1:] & ~points["m"][:, :, :1]).any()
    angles_sum = np.zeros(5)
    for j in range(0, len(points), 128):
        batch = points[j:j+128].reshape(-1)
        w = np.maximum(batch["n"] @ dirs[0].T, 0)
        for i in range(5):
            mask = np.unpackbits(batch["m"][:, i].copy().view("u1"), bitorder="little").reshape(-1, 64)
            angles_sum[i] += (mask * w).sum()
    lights = np.fromfile(out / "lights.f32", "<f4").reshape(4, 3)
    m = np.fromfile(out / "eval.bin", "u1").reshape(-1, 128)
    assert m.shape == points.shape and (m < 16).all()
    v = (m & 1) * np.maximum(points["n"] @ lights[0], 0)
    ref = [float((v * ((m >> i) & 1)).sum() / v.sum()) for i in [1, 2, 3]]
    if np.array_equal(lights[0], lights[1]):
        assert not (((m >> 1) ^ m) & 1).any()
    path = out / "cluster.bin.vmat"
    count = int(np.fromfile(path, "<u4", count=5)[4])
    lobes = np.fromfile(path, "<f4", offset=80+count*12).reshape(-1, 11)
    assert len(lobes) == len(points)
    front = lobes[:, 0] * np.maximum(0, lobes[:, 1:4] @ lights[0])
    missing = (v.sum(axis=1) == 0)
    stats = dict(lobes=len(points), samples=int(points.size), near_deg=[0, 2, 5, 10, 20],
                 near_visibility=(angles_sum / angles_sum[0]).tolist(),
                 center_visibility=ref, unsupported_center_lobes=int(missing.sum()),
                 center_front_lobes=int((front > 0).sum()),
                 center_unsupported_front_lobes=int((missing & (front > 0)).sum()),
                 center_unsupported_projected_fraction=float(front[missing].sum() / front.sum()))
    print(stats)
    (out / "verified.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    for task in sys.argv[1:]:
        {"build": build, "bake": bake, "pack": pack, "verify": verify}[task]()
