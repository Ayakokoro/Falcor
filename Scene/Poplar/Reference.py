"""CPU path tracing of the original segmented micro-CT, without smoothing.

Run python -B Scene/Poplar/Reference.py --width 160 --spp 256 at the Falcor root.
The first invocation compiles Reference.cpp into build/Poplar. The only Python
dependency is NumPy. No scene imports, GPU, or precomputed GP grids are used.
"""
import argparse
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[1] / "build/Poplar"
ALBEDO = (.65, .46, .26)
SUN = (-.45, .6, 1.)
IRRADIANCE = 4.
LIGHTING = np.array((*ALBEDO, *SUN, IRRADIANCE), dtype=np.float64)
ANGLES = dict(front=0., oblique=30.)
THREADS = min(os.cpu_count() or 1, 16)


def native():
    source = HERE / "Reference.cpp"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    binary = OUTPUT / ("PoplarReference.dll" if os.name == "nt" else "PoplarReference.so")
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        if os.name == "nt":
            sys.path.insert(0, str(HERE.parent / "MountainCloud"))
            from PrepareTwoScaleCloud import msvc_environment
            sys.path.pop(0)
            compiler, env = msvc_environment()
            subprocess.run([compiler, "/nologo", "/EHsc", "/std:c++17", "/O2", "/openmp",
                            "/MD", "/LD", source, "/link", "/out:" + binary.name],
                           cwd=OUTPUT, env=env, check=True)
        else:
            subprocess.run(["c++", "-O3", "-fopenmp", "-shared", "-fPIC", "-std=c++17",
                            source, "-o", binary], cwd=OUTPUT, check=True)
    lib = ct.CDLL(str(binary))
    volume = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=3, flags="C_CONTIGUOUS")
    fp64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fp32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.poplarProbe.argtypes = [volume, ct.c_int, fp64, ct.c_int, fp64]
    lib.poplarProbe.restype = None
    lib.poplarRender.argtypes = [volume, ct.c_int, ct.c_int, ct.c_int, ct.c_uint32,
                                 ct.c_double, fp64, ct.c_int, fp32]
    lib.poplarRender.restype = None
    return lib


def trace(lib, solid_xyz, width, spp, seed, degrees, threads):
    n = len(solid_xyz)
    if solid_xyz.shape != (n, n, n) or not 1 <= n <= 1024:
        raise ValueError("Expected a cubic XYZ array")
    if not 1 <= width <= 8192 or not 1 <= spp <= 2**24 or not 1 <= threads <= 256:
        raise ValueError("Invalid resolution, sample count, or thread count")
    out = np.empty((width, width, 8), np.float32)
    lib.poplarRender(solid_xyz, n, width, spp, seed, degrees, LIGHTING, threads, out)
    if not np.isfinite(out).all() or np.any(out[:, :, 5:] < 0):
        raise ValueError("Invalid reference output")
    if np.any(np.linalg.norm(out[:, :, 2:5], axis=-1) > out[:, :, 0] + 1e-6):
        raise ValueError("Invalid premultiplied normal")
    return out


def check(lib):
    # A solid cut cube has an exactly known radiance over its front face.
    cube = np.ones((8, 8, 8), np.uint8)
    img = trace(lib, cube, 32, 8, 777, 0., 2)
    center = img[8:24, 8:24]
    np.testing.assert_array_equal(center[..., 0], 1.)
    np.testing.assert_array_equal(center[..., 4], 1.)
    assert center[..., 1].min() >= 3.5
    expected = np.multiply(ALBEDO, IRRADIANCE * SUN[2] / (np.linalg.norm(SUN)*np.pi))
    np.testing.assert_allclose(center[..., 5:] / expected, 1., atol=1e-6)
    np.testing.assert_array_equal(img[0], 0.)
    # A known empty channel between two axis-aligned walls.
    cube.fill(0)
    cube[1, 2, 3] = 1
    cube[1, 2, 6] = 1
    rays = np.array([[1.5, 2.5, 9, 0, 0, -1], [1.5, 2.5, 5, 0, 0, -1],
                     [1.5, 2.5, 5, 0, 0, 1], [2.5, 2.5, 9, 0, 0, -1]], float)
    hits = np.empty((len(rays), 4))
    lib.poplarProbe(cube, 8, rays, len(rays), hits)
    np.testing.assert_array_equal(hits, [[2, 0, 0, 1], [1, 0, 0, 1],
                                         [1, 0, 0, -1], [-1, 0, 0, 0]])
    # Check random oblique rays against all occupied voxel boxes independently.
    rng = np.random.default_rng(68)
    cube = np.uint8(rng.random((9, 9, 9)) < .15)
    cells = np.argwhere(cube)
    origins = rng.uniform(-4., 13., (1200, 3))
    origins[:, 2] = 12.
    directions = rng.uniform(0., 9., origins.shape) - origins
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    u = (cells[None] - origins[:, None]) / directions[:, None]
    v = u + 1. / directions[:, None]
    near = np.minimum(u, v)
    t = near.max(axis=-1)
    t[t >= np.maximum(u, v).min(axis=-1)] = np.inf
    idx = np.arange(len(t))
    first = t.argmin(axis=1)
    good = np.isfinite(t[idx, first])
    axes = near[idx, first].argmax(axis=-1)
    ref = np.zeros((len(t), 4))
    ref[:, 0] = np.where(good, t[idx, first], -1.)
    ref[idx, 1+axes] = -np.sign(directions[idx, axes])*good
    rays = np.hstack((origins, directions))
    hits = np.empty_like(ref)
    lib.poplarProbe(cube, 9, rays, len(rays), hits)
    np.testing.assert_allclose(hits, ref, atol=1e-10)
    print("Cube radiance, axis DDA and 1200 independent oblique slab tests passed.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--seed", type=int, default=37183)
    p.add_argument("--threads", type=int, default=THREADS)
    p.add_argument("--views", choices=tuple(ANGLES), nargs="+", default=list(ANGLES))
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    lib = native()
    check(lib)
    if args.check_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "Poplar-500.npz") as source:
        if str(source["axes"]) != "ZYX" or source["solid"].shape != (500, 500, 500):
            raise ValueError("Unexpected scan layout")
        volume = np.ascontiguousarray(source["solid"].transpose(2, 1, 0), np.uint8)
    for view in args.views:
        start = time.perf_counter()
        data = trace(lib, volume, args.width, args.spp, args.seed, ANGLES[view], args.threads)
        hit, depth, normal, rgb = data[..., 0], data[..., 1], data[..., 2:5], data[..., 5:]
        target = args.out / f"ref-{view}.npz"
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, hit=hit, depth=depth, normal=normal, radiance=rgb,
                            angle=ANGLES[view], width=args.width, spp=args.spp, seed=args.seed,
                            sun=SUN, albedo=ALBEDO, irradiance=IRRADIANCE, max_bounces=20)
        temp.replace(target)
        print(target, f"{time.perf_counter()-start:.2f}s", "hit", hit.mean(),
              "RGB", rgb.mean(axis=(0, 1), dtype=float), flush=True)


if __name__ == "__main__":
    main()
