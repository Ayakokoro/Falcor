"""Reproduce the textured-mesh control experiment in build/LenticularWeave/GenericProbe."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BIN = ROOT / "build/windows-vs2022/bin/Release"
WORK = ROOT / "build/LenticularWeave"
OUT = WORK / "GenericProbe"
# These are output node counts. Within each pair the input JSM1 file is identical.
GENERIC = [
    ("base", "input", (233, 117, 59), None),
    ("independent", "input", (233, 117, 59), "base"),
    ("weak257", "matched257", (117, 59), None),
    ("strong257", "strong257", (117, 59), None),
    ("strong-independent", "strong257", (117, 59), "strong257"),
]
SPECIAL = [("aware", "input", (201, 101, 51)), ("strong-aware", "strong257", (101, 51))]


def invoke(*args):
    cmd = list(map(str, args))
    print(subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def script(name, *args):
    invoke(sys.executable, "-B", "-u", HERE / name, *args)


def inputs():
    for slope in (0.85, 2):
        for stage in ("mesh", "integrate"):
            script(
                "Validate.py",
                "--stage",
                stage,
                "--angles",
                -45,
                0,
                45,
                "--no-along",
                "--yarn-slope",
                slope,
            )
    for name, mesh, n, cells in [
        ("input", HERE, 465, 232),
        ("weak257", HERE, 257, 116),
        ("strong257", WORK / "yarn-2", 257, 116),
    ]:
        invoke(
            BIN / "MeshSDFBake.exe",
            mesh / "LenticularWeave.obj",
            OUT / f"{name}.jsm",
            "--joint-samples",
            "-r",
            n,
            "--material-resolution",
            cells,
            "--samples-per-cell",
            32,
            "--padding-fraction",
            0.08,
        )
    script("InspectGeneric.py", "--pair-samples")


def bake():
    for name, source, levels, match in GENERIC:
        dst = OUT / name / "Joint.gpis"
        args = ["--independent"] if match else []
        script(
            ROOT / "scripts/JointGPIS.py",
            OUT / f"{source}.jsm",
            dst,
            "-r",
            levels[0],
            "--lod",
            *levels[1:],
            *args,
        )
        dst.replace(dst.with_name(f"Joint-{levels[0]}.gpis"))
    for name, source, levels in SPECIAL:
        script(
            "BakeJoint.py",
            "--observations",
            OUT / f"{source}.jsm",
            "--output",
            OUT / name,
            "--resolutions",
            *levels,
            "--yarn-slope",
            2 if name == "strong-aware" else 0.85,
        )


def images(name):
    return OUT / ("paired-aware-images" if name == "aware" else f"{name}-images")


def render():
    for name, _, levels, match in GENERIC + [(*item, None) for item in SPECIAL]:
        args = ["--reference-slope", 2] if name.startswith("strong") else []
        if name == "strong-aware":
            args.extend(["--prefix", "Joint-yarn2"])
        if match:
            args.extend(["--match", images(match)])
        script(
            "ValidateGeneric.py",
            "--fields",
            OUT / name,
            "--output",
            images(name),
            "--levels",
            *levels,
            *args,
        )
    for case in ("weak", "strong"):
        script("ValidateGenericMaterial.py", "--case", case)


def report():
    script("ValidateGenericMaterial.py", "--check")
    script("InspectGeneric.py")
    script("ReportGeneric.py")


if __name__ == "__main__":
    stages = [inputs, bake, render, report]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", default="all", choices=["all", *(s.__name__ for s in stages)]
    )
    selected = parser.parse_args().stage
    OUT.mkdir(exist_ok=True, parents=True)
    os.environ.update(
        PYTHONUTF8="1",
        FALCOR_DEVMODE="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=str(BIN / "python"),
        PATH=str(BIN) + os.pathsep + os.environ["PATH"],
    )
    for stage in stages:
        if selected in ("all", stage.__name__):
            stage()
