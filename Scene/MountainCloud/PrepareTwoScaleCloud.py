"""Build matched coarse density, fit and validation data for the Sunrise experiment.

Run python -B Scene/MountainCloud/PrepareTwoScaleCloud.py after preparing the
Disney assets in Sunrise.md. Requires NumPy and Falcor's Windows Release build.
The _16 and _ref files sample the same cloud at different cross-section points.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

SCENE = Path(__file__).resolve().parent
ROOT = SCENE.parents[1]
BUILD = ROOT / "build/windows-vs2022"
BIN = BUILD / "bin/Release"
ASSETS = ROOT / "build/sunrise"
N = 16
H = .021
EXTINCTION = 13.
ORIGIN = [-6., 0., -5.5]
SHAPE = (32, 6, 35)  # Full 16-cell blocks, ZYX.
GRID = tuple(n * N + 1 for n in SHAPE)


def reference(grid):
    # Integrate trilinear density exactly along each fine grid edge. Interpolate
    # those optical depths bilinearly to get the depth for any axial subray.
    blocks = np.lib.stride_tricks.sliding_window_view(grid, (N + 1,) * 3)[::N, ::N, ::N]
    if blocks.shape[:3] != SHAPE:
        raise ValueError("Sunrise grid size mismatch")
    mean_density = np.empty(SHAPE)
    directions = [f"{sign}_{axis}" for axis in "zyx" for sign in ("pos", "neg")]
    train, test = [{d: np.zeros((*SHAPE, N + 1)) for d in directions} for _ in range(2)]
    for curves in (train, test):
        for values in curves.values():
            values[..., 0] = 1.
    # Two-point Gauss-Legendre quadrature on each transverse fine interval.
    q = .5 - .5 / np.sqrt(3.)
    # Each fitted curve integrates 16x16 transverse centers. Validation
    # uses 32x32 rays at disjoint positions in exactly the same block.
    samples = ((train, (.5,), 1.), (test, (q, 1. - q), .25))
    for z, layer in enumerate(blocks):
        for axis, label in enumerate("zyx", start=2):
            a = np.moveaxis(layer, axis, -1).astype(np.float64)
            tau = (.5 * H * EXTINCTION) * (a[..., 1:] + a[..., :-1])
            np.cumsum(tau, axis=-1, out=tau)
            left, right = tau[..., :-1, :], tau[..., 1:, :]
            for curves, offsets, weight in samples:
                for x in offsets:
                    row = (1. - x) * left + x * right
                    for y in offsets:
                        depth = (1. - y) * row[..., :-1, :, :] + y * row[..., 1:, :, :]
                        if curves is train:
                            avg = depth[..., -1].mean((-1, -2)) / (N * EXTINCTION * H)
                            if label == 'z':
                                mean_density[z] = avg
                            elif not np.allclose(avg, mean_density[z], rtol=1e-10, atol=1e-12):
                                raise ValueError("Inconsistent integrated density across axes")
                        # Opposite rays ending at the same cut cover the suffix.
                        rev = np.empty_like(depth)
                        rev[..., :-1] = depth[..., -1:] - depth[..., -2::-1]
                        rev[..., -1] = depth[..., -1]
                        curves["pos_" + label][z, ..., 1:] += weight * np.exp(-depth).mean((-2, -3))
                        curves["neg_" + label][z, ..., 1:] += weight * np.exp(-rev).mean((-2, -3))
    lower = np.exp(-EXTINCTION * N * H * mean_density)
    for curves in (train, test):
        for name, values in curves.items():
            if (not np.isfinite(values).all() or np.any(np.diff(values, axis=-1) > 1e-12)
                    or np.any(values[..., -1] < lower - 1e-12)):
                raise ValueError(f"Transmission monotonicity or Jensen check failed for {name}")
        for axis in "zyx":
            if not np.allclose(curves["pos_" + axis][..., -1], curves["neg_" + axis][..., -1], atol=1.e-12, rtol=0):
                raise ValueError(f"Forward and reverse exit transmission disagree for {axis}")
    return mean_density, train, test


def prepare(name, asset, reader, folder):
    env = os.environ.copy()
    env["PATH"] = str(BIN) + os.pathsep + env["PATH"]
    data = subprocess.check_output([reader, asset, *map(str, GRID[::-1])], env=env)
    volume = np.frombuffer(data, dtype="<f4").reshape(GRID)
    if not np.isfinite(volume).all() or volume.min() < 0 or volume.max() <= 0:
        raise ValueError("Expected a finite nonnegative cloud volume")
    mean_density, train, test = reference(volume)
    metadata = dict(origin_xyz=ORIGIN, distances=H * np.arange(N + 1), extinction=EXTINCTION)
    for suffix, curves in (("16", train), ("ref", test)):
        dest = folder / f"{name}_{suffix}.npz"
        temp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(temp, mean_density=mean_density, **metadata, **curves)
        temp.replace(dest)
    delta = np.stack([train[k][..., 1:] - test[k][..., 1:] for k in train])
    print(name, "mean density", mean_density.mean(), "transmission RMSE (pp)", 100 * np.sqrt(np.mean(delta**2)),
          "max absolute (pp)", 100 * np.max(np.abs(delta)), flush=True)


def msvc_environment():
    """Locate the x64 toolchain used by the Windows Falcor build."""
    env = os.environ.copy()
    if not shutil.which("cl.exe"):
        cache = (BUILD / "CMakeCache.txt").read_text(encoding="utf8")
        vs = next(line.split("=", 1)[1] for line in cache.splitlines()
                  if line.startswith("CMAKE_GENERATOR_INSTANCE:INTERNAL="))
        env["FALCOR_VCVARS"] = str(Path(vs) / "VC/Auxiliary/Build/vcvars64.bat")
        variables = subprocess.check_output(
            'cmd.exe /d /s /u /c call "%FALCOR_VCVARS%" >nul && set', env=env).decode("utf-16le")
        env = {k.upper(): v for k, _, v in (s.partition("=") for s in variables.splitlines()) if k}
    compiler = shutil.which("cl.exe", path=env["PATH"])
    if not compiler:
        raise RuntimeError("Run from the VS 2022 x64 developer shell.")
    return compiler, env


def compile_reader(folder):
    """Use the same compiler and OpenVDB dependency as the Windows build."""
    source = SCENE / "Tools/ReadSunriseDensity.cpp"
    exe = folder / "ReadSunriseDensity.exe"
    if exe.exists() and exe.stat().st_mtime >= source.stat().st_mtime:
        return exe
    compiler, env = msvc_environment()
    deps = ROOT / "external/packman/deps"
    subprocess.run([compiler, "/nologo", "/EHsc", "/std:c++17", "/bigobj", "/MD", "/O2", "/DNDEBUG",
                    "/DNOMINMAX", "/D_USE_MATH_DEFINES", "/D__TBB_NO_IMPLICIT_LINKAGE=1",
                    f"/I{deps / 'include'}", f"/I{deps / 'include/OpenEXR'}", source, "/link",
                    f"/libpath:{deps / 'lib'}", "openvdb.lib", "tbb.lib", "Imath-3_1.lib"],
                   env=env, cwd=folder, check=True)
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSETS / "two-scale")
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    raw = ASSETS / "phase/raw.vdb"
    if not raw.exists():
        from ValidateSunrisePhase import bake_unfiltered_cloud
        bake_unfiltered_cloud(folder)
        raw = folder / "raw.vdb"
    reader = compile_reader(folder)
    for name, asset in (("raw", raw), ("filtered", ASSETS / "SunriseClouds.vdb")):
        print("Preparing", asset.resolve(strict=True), flush=True)
        prepare(name, asset, reader, folder)


if __name__ == "__main__":
    main()
