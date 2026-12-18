"""Bake isMountainA foliage alone on the original M1 lattice and prepare Mogwai."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from bake_coast_vegetation import BAKER, check, layout


HERE = Path(__file__).resolve().parent
NAME = "isMountainAVegetation"


def source_text(assets):
    text = (assets / "isMountainA/isMountainA.pbrt").read_text(encoding="utf-8-sig")
    text, removed = re.subn(r'(?m)^[ \t]*ObjectInstance "isMountainA"[ \t]*$', '', text)
    if removed != 1:
        raise ValueError("Expected one isMountainA terrain placement")
    for group in ("xgFoliageC", "xgCocoPalms", "xgBreadFruit"):
        name = f"isMountainA/{group}/isMountainA_{group}.pbrt"
        if text.count(f'Include "{name}"') != 1 or not (assets / name).is_file():
            raise ValueError(f"Missing or duplicate vegetation group {name}")
    return 'WorldBegin\nInclude "materials.pbrt"\n' + text


def write_scene(grid, assets):
    # This isolated view has one opaque PLY. Use the existing opaque coast slot.
    terrain = (assets / "isMountainA/isMountainA_geometry_00001.ply").resolve(strict=True)
    ocean = (assets / "osOcean").resolve(strict=True)
    for i in (1, 2):
        (ocean / f"osOcean_geometry_{i:05d}.ply").resolve(strict=True)
    scene = dict(prototypes=[dict(file=grid.resolve(strict=True).as_posix())],
                 instances=[dict(prototype=0)],
                 ocean=dict(directory=ocean.as_posix(), eta=1.1),
                 coast=dict(file=terrain.as_posix(), albedo=[0.22]*3))
    path = grid.parent / "scene-mountain-vegetation.json"
    path.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    for script in ("open_hybrid.py", "open_mountain_vegetation.py"):
        shutil.copyfile(HERE / script, grid.parent / script)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve(strict=True)
    folder = args.root.resolve() / "grids" / NAME
    original = folder.parent / "isMountainA/isMountainA.bin"
    grid = folder / f"{NAME}.bin"
    source = folder / "source.pbrt"
    expected = source_text(assets)
    if source.exists() and source.read_text(encoding="utf-8-sig") != expected:
        raise ValueError(f"Unexpected source file {source}")
    if not args.check_only and not grid.with_suffix(".bin.meta").exists():
        folder.mkdir(parents=True, exist_ok=True)
        source.write_text(expected, encoding="utf-8")
        command = list(map(str, [
            BAKER, source, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
            "--grid-layout", *layout(original), "-s", 1024, "-l", 3, "--no-visibility-bitmask",
            "--clip-tile-size", 16, "--tile-workers", 4, "--threads", 24, "--max-polygons-per-node", 0,
            "--clip-backend", "cpu", "--projection-backend", "cpu", "--clean",
            "--tile-checkpoints", folder / "checkpoints", "--tmp-dir", folder / "scratch", "-o", grid,
        ]))
        (folder / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        with (folder / "bake.log").open("ab") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    print(json.dumps(check(grid, original), indent=2))
    if not args.check_only:
        print(write_scene(grid, assets))


if __name__ == "__main__":
    main()
