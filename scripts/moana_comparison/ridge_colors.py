"""Prepare the same linear, per-quad Mountain B albedo for Falcor and the PBRT adapter."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from bake_mountain_low_growth import MOUNTAINS, REPO
from merge_dunes_terrain import read_surface
from merge_mountain_b_terrain import FACE_COUNTS, terrain_files


WORK = REPO / "build/moana-ridge-render"
EXE = WORK / "ridge_ptex.exe"
CPP = Path(__file__).with_name("ridge_ptex.cpp").resolve()


def build_extractor():
    if EXE.is_file() and EXE.stat().st_mtime >= CPP.stat().st_mtime:
        return
    WORK.mkdir(parents=True, exist_ok=True)
    vs = Path(os.environ.get("VSINSTALLDIR", "C:/Program Files/Microsoft Visual Studio/2022/Community"))
    inc = REPO / "build/isMountainA-pbrt-reference-src/src/ext/ptex/src/ptex"
    lib = REPO / "build/isMountainA-pbrt-reference-build/src/ext"
    cmd = WORK / "build_ridge_ptex.cmd"
    cmd.write_text(
        f'@call "{vs / "Common7/Tools/VsDevCmd.bat"}" -arch=x64 -no_logo\n'
        'if errorlevel 1 exit /b 1\n'
        f'cl /nologo /MD /std:c++20 /EHsc /O2 /DPTEX_STATIC /I"{inc}" "{CPP}" '
        f'"{lib}/ptex/src/ptex/Release/Ptex.lib" "{lib}/zlib/Release/zs.lib" '
        f'"{lib}/libdeflate/Release/deflate.lib"\n',
        encoding="utf-8",
    )
    subprocess.run([cmd], cwd=WORK, check=True)


def sources(folder, textures):
    meshes = terrain_files(folder)
    scene = (folder / "isMountainB_geometry.pbrt").read_text(encoding="utf-8-sig")
    names = re.findall(r'"/?\.\./textures/isMountainB/Color/([^/"]+\.ptx)"', re.sub(r"#[^\n]*", "", scene))
    if len(names) != len(meshes):
        raise ValueError("Expected one color texture for each Mountain B surface")
    for mesh, name, count in zip(meshes, names, FACE_COUNTS):
        # The hardware intersection supplies triangle ID and barycentrics. Verify that
        # every pair addresses a single Ptex face with the UV convention in Ocean.slang.
        _, points, faces = read_surface(mesh)
        triangles = np.frombuffer(faces, dtype=[("n", "u1"), ("i", "<u4", 3), ("id", "<u4")])
        if (len(triangles) != count or np.any(triangles["n"] != 3)
                or np.any(triangles["id"] != np.arange(count) // 2)):
            raise ValueError(f"Unexpected quad ordering in {mesh}")
        uv = np.frombuffer(points, dtype="<f4").reshape(-1, 8)[triangles["i"], 6:8]
        if np.any(uv.reshape(-1, 6, 2) != [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]):
            raise ValueError(f"Unexpected UV orientation in {mesh}")
        yield (textures / name).resolve(strict=True), count // 2


def main():
    default = Path(os.getenv("MOANA_GRIDS", Path.home() / "MoanaVoxelBakes"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", default / "island/island/pbrt-v4"))
    parser.add_argument("--textures", type=Path, default=default / "restore/mountainB/textures/isMountainB/Color")
    parser.add_argument("--side", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--output", type=Path, default=MOUNTAINS / "mountainB-colors.rgp")
    args = parser.parse_args()
    inputs = list(sources(args.assets / "isMountainB", args.textures))
    build_extractor()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Match PBRT v4 SpectrumPtexTexture's default gamma for these RGB8 sources.
    linear = (np.arange(256, dtype=np.float32) / 255.0) ** 2.2
    temp = args.output.with_suffix(".rgp.tmp")
    with temp.open("wb") as dst:
        total = sum(FACE_COUNTS) // 2
        dst.write(struct.pack("<4I", 0x31504752, total, args.side, 3))
        for texture, count in inputs:
            raw = WORK / (texture.stem + ".rgb8")
            subprocess.run([EXE, texture, str(count), str(args.side), raw], check=True)
            pixels = np.fromfile(raw, np.uint8).reshape(count, args.side, args.side, 3)
            linear[pixels].astype("<f4", copy=False).tofile(dst)
    if temp.stat().st_size != 16 + total * 12 * args.side**2:
        raise ValueError("Unexpected atlas length")
    temp.replace(args.output)
    print(args.output, total, "quads", args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
