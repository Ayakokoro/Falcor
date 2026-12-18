"""Bake all ten isBeach scatter groups on the original four-level 1024³ grid."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from bake_coast_vegetation import BAKER, check, layout


NAME = "isBeachScatter"
GROUPS = ("xgGrass", "xgFibers", "xgHibiscus", "xgStones", "xgShells", "xgSeaweed",
          "xgPebbles", "xgShellsSmall", "xgPalmDebris", "xgGroundCover")


def source_text(assets):
    beach = assets / "isBeach"
    entry = (beach / "isBeach.pbrt").read_text(encoding="utf-8-sig")
    # Keep the object library for the scattered instances. Only drop the
    # placement of the sand mesh, which the renderer draws in world space.
    entry, count = re.subn(r'(?m)^[ \t]*ObjectInstance[ \t]+"isBeach"[ \t]*$', "", entry)
    if count != 1:
        raise ValueError("Expected one isBeach sand placement")
    source = 'WorldBegin\nInclude "materials.pbrt"\n' + entry
    active = re.sub(r"(?m)#.*$", "", source)
    files = ["materials.pbrt", "isBeach/objects.pbrt",
             *(f"isBeach/{g}/isBeach_{g}.pbrt" for g in GROUPS)]
    if (re.findall(r'\b(?:Include|Import)\s+"([^"]+)"', active) != files
            or re.search(r"\b(?:ObjectInstance|Shape)\b", active)):
        raise ValueError("Expected only the ten isBeach scatter groups and their libraries")
    for name in files:
        (assets / name).resolve(strict=True)
    transforms = re.findall(r"\bTransform\s*\[([^]]+)\]", active)
    if len(transforms) != 1 or list(map(float, transforms[0].split())) != [int(i % 5 == 0) for i in range(16)]:
        raise ValueError("The sand mesh must be in world space")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--tile-workers", type=int, choices=range(1, 17), default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--update-full-island", action="store_true",
                        help="After validating all four levels, switch both full-island views to the split beach")
    args = parser.parse_args()
    if args.prepare_only and args.update_full_island:
        parser.error("A prepared source alone cannot replace a grid")
    root = args.root.resolve(strict=True)
    assets = args.assets.resolve(strict=True)
    original = root / "grids/isBeach/isBeach.bin"
    folder = root / "grids" / NAME
    source = folder / "source.pbrt"
    grid = folder / (NAME + ".bin")
    expected = source_text(assets)
    if source.exists() and source.read_text(encoding="utf-8-sig") != expected:
        raise ValueError(f"Unexpected existing source {source}")
    complete = all(grid.with_suffix(ext).is_file() for ext in (".bin", ".bin.vmat", ".bin.meta"))
    if not args.check_only and (args.prepare_only or not complete):
        command = list(map(str, [
            BAKER, source, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
            "--grid-layout", *layout(original), "-s", 1024, "--lod-levels", 3,
            "--clip-tile-size", 8, "--tile-workers", args.tile_workers, "--threads", 16,
            "--max-polygons-per-node", 0, "--no-visibility-bitmask",
            "--clip-backend", "cpu", "--projection-backend", "cpu", "--clean",
            "--tile-checkpoints", folder / "checkpoints", "--tmp-dir", folder / "scratch", "-o", grid,
        ]))
        folder.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            source.write_text(expected, encoding="utf-8")
        (folder / "command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
        if args.prepare_only:
            print(source, folder / "command.json", sep="\n")
            return
        print("Baking isBeach scatter. Progress log", folder / "bake.log", flush=True)
        with (folder / "bake.log").open("ab") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    result = check(grid, original)
    if result["levels"][0] >= check(original)["levels"][0]:
        raise ValueError("Expected fewer occupied leaves after removing the beach surface")
    print(json.dumps(result, indent=2), flush=True)
    if args.update_full_island:
        prepare = Path(__file__).with_name("prepare_full_island.py")
        cmd = [sys.executable, "-B", str(prepare), "--root", str(root), "--beach-scatter"]
        if not args.check_only:
            subprocess.run(cmd, check=True)
        subprocess.run([*cmd, "--check-only"], check=True)


if __name__ == "__main__":
    main()
