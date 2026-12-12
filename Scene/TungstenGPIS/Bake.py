"""Recreate the four local .gpis assets from a Tungsten gpis-scenes folder on Windows."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build/windows-vs2022"
OBJECTS = ("ChessSet", "CoffeeMug", "Statue", "DragonGPIS")


def compile_baker(folder, source_name="Bake.cpp", executable="TungstenBake.exe"):
    cache = (BUILD / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    vs = next(Path(line.split("=", 1)[1]) for line in cache if line.startswith("CMAKE_GENERATOR_INSTANCE:"))
    vcvars = (vs / "VC/Auxiliary/Build/vcvars64.bat").resolve(strict=True)
    deps = (ROOT / "external/packman/deps").resolve(strict=True)
    args = [
        "cl.exe", "/nologo", "/EHsc", "/std:c++17", "/MD", "/O2", "/bigobj", "/DNOMINMAX",
        "/DNDEBUG", "/D__TBB_NO_IMPLICIT_LINKAGE=1",
        *["/I" + str(deps / "include" / d) for d in ("", "Imath", "OpenEXR")],
        str(ROOT / "Scene/TungstenGPIS" / source_name), "/Fe" + executable, "/link", "/LIBPATH:" + str(deps / "lib"),
        "openvdb.lib", "tbb.lib", "blosc.lib", "Imath-3_1.lib",
    ]
    command = f'call "{vcvars}" && ' + subprocess.list2cmdline(args)
    subprocess.run(command, cwd=folder, shell=True, check=True)
    return folder / executable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "sparse-conv-gpis-tungsten/gpis-scenes")
    parser.add_argument("--scene", choices=OBJECTS, action="append", help="Repeat to select multiple scenes. Defaults to all four.")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    folder = ROOT / "build/tungsten-import"
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = str(BUILD / "bin/Release") + os.pathsep + env["PATH"]
    baker = compile_baker(folder)
    for scene in args.scene or OBJECTS:
        output = ROOT / "Scene" / scene / (scene + ".gpis")
        # Keep the previous working file until the entire new payload has been written.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            result = Path(tmp) / output.name
            subprocess.run([baker, source, scene, result], check=True, env=env)
            result.replace(output)
        print(f"{output}  {output.stat().st_size / 2**20:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()

