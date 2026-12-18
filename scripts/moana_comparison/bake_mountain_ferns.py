"""Bake only Mountain B's ferns on its original 1024^3 lattice.

Completed tiles survive interruption. Run without arguments to start/resume,
or pass --check-only to inspect the finished grid and companion files.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess

from bake_coast_vegetation import BAKER, REPO, check, layout

ROOT = Path(os.getenv("MOANA_GRIDS", Path.home() / "MoanaVoxelBakes"))
ASSETS = Path(os.getenv("MOANA_PBRT", ROOT / "island/island/pbrt-v4"))
OLD = ROOT / "grids/isMountainB/isMountainB.bin"
WORK = REPO / "build/moana-mountain-ferns"
GRID = REPO / "resource/comparison_bakes/Moana/mountain-instances/grids/isMountainBFerns.bin"
GROUP = "isMountainB/xgFern/isMountainB_xgFern.pbrt"


def active(path):
    return re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8-sig"))


def fern_source():
    # The original identity parent leaves all XGen placements in world space.
    scene = " ".join(active(ASSETS / "isMountainB/isMountainB.pbrt").split())
    matrix = "Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ]"
    if scene.count("Transform") != 1 or matrix not in scene or scene.count(f'Include "{GROUP}"') != 1:
        raise ValueError("Unexpected MountainB fern placement")
    library = active(ASSETS / "isMountainB/objects.pbrt")
    pattern = r'ObjectBegin\s+"(xgFern_[^"]+)"\s+Include\s+"([^"]+)"\s+ObjectEnd'
    entries = re.findall(pattern, library)
    names = {f"xgFern_fern{i:04}_mod" for i in range(1, 15)}
    if len(entries) != len(names) or {name for name, _ in entries} != names:
        raise ValueError("Expected fourteen fern definitions")
    lines = ["WorldBegin", 'Include "materials.pbrt"']
    for name, geo in entries:
        if geo != f"isMountainB/xgFern/{name}_geometry.pbrt":
            raise ValueError(geo)
        text = active(ASSETS / geo)
        shapes = re.findall(r'NamedMaterial\s+"ferns"\s+Shape\s+"plymesh"\s+"string filename"\s+"([^"]+)"', text)
        if len(shapes) != 2 or text.count("Shape") != 2:
            raise ValueError(f"Unexpected fern geometry in {geo}")
        for i, (mesh, faces) in enumerate(zip(shapes, (2840, 524)), start=1):
            with (ASSETS / mesh).open("rb") as f:
                header = f.read(512).split(b"end_header")[0].splitlines()
            if mesh != f"{geo[:-5]}_{i:05}.ply" or f"element face {faces}".encode() not in header:
                raise ValueError(f"Unexpected fern triangles in {mesh}")
        lines.extend(["AttributeBegin", f'ObjectBegin "{name}"', f'Include "{geo}"',
                      "ObjectEnd", "AttributeEnd"])
    counts = Counter()
    # Validate the exact statement sequence, retaining the original include to
    # avoid re-serializing or rounding any of the PBRT transform matrices.
    phase = 0
    with (ASSETS / GROUP).open("rb") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(b"#"):
                continue
            if phase == 0 and line == b"AttributeBegin":
                phase = 1
            elif phase == 1 and line.startswith(b"ConcatTransform [") and line.endswith(b"]"):
                phase = 2
            elif phase == 2 and line.startswith(b'ObjectInstance "'):
                counts[line.split(b'"')[1].decode()] += 1
                phase = 3
            elif phase == 3 and line == b"AttributeEnd":
                phase = 0
            else:
                raise ValueError(f"Unexpected XGen placement statement {line[:64]!r}")
    if phase or set(counts) != names or sum(counts.values()) != 1114078:
        raise ValueError(f"Unexpected fern counts {counts}")
    lines += ["AttributeBegin", matrix, f'Include "{GROUP}"', "AttributeEnd"]
    return "\n".join(lines) + "\n", counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--check-only", action="store_true")
    options = ap.parse_args()
    if not options.check_only and not GRID.with_suffix(".bin.meta").is_file():
        WORK.mkdir(parents=True, exist_ok=True)
        GRID.parent.mkdir(parents=True, exist_ok=True)
        source = WORK / "ferns.pbrt"
        content, counts = fern_source()
        if not source.exists():
            source.write_text(content, encoding="utf-8")
        if source.read_text(encoding="utf-8") != content:
            raise ValueError("The previous run used a different fern source")
        cmd = list(map(str, [
            BAKER, source, "--pbrt-root", ASSETS, "--pbrt-diffuse-fallback",
            "--grid-layout", *layout(OLD), "-s", 1024, "-l", 3,
            "--clip-tile-size", 16, "--tile-workers", options.workers, "--threads", options.threads,
            "--clip-backend", "cpu", "--projection-backend", "cpu",
            "--max-polygons-per-node", 0, "--no-visibility-bitmask", "--clean",
            "--tile-checkpoints", WORK / "checkpoints", "--tmp-dir", WORK / "scratch", "-o", GRID,
        ]))
        job = dict(command=cmd, placements=counts, triangleCount=sum(counts.values()) * 3364)
        (WORK / "job.json").write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        print(f"{sum(counts.values()):,} placements, {job['triangleCount']:,} triangles", flush=True)
        with (WORK / "bake.log").open("wb") as log:
            subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    result = check(GRID, OLD)
    print(json.dumps(result, indent=2))
    if not options.check_only:
        (WORK / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
