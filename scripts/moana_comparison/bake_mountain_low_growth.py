"""Bake the disabled Mountain B ground cover in world space, then add it once to the island."""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from bake_coast_vegetation import BAKER, REPO, check, layout
from merge_mountain_b_terrain import merge_terrain


NAME = "isMountainBLowGrowth"
GROUP = "isMountainB/xgLowGrowth/isMountainB_xgLowGrowth.pbrt"
MOUNTAINS = REPO / "resource/comparison_bakes/Moana/mountain-instances"
BASE = MOUNTAINS / "scene-fern-instances.json"


def make_input(assets):
    scene = (assets / "isMountainB/isMountainB.pbrt").read_text(encoding="utf-8-sig")
    if not re.search(r'(?m)^\s*#+\s*Include\s+"' + re.escape(GROUP) + r'"\s*$', scene):
        raise ValueError("Expected the disabled xgLowGrowth include in the original scene")
    if not (assets / GROUP).is_file():
        raise FileNotFoundError(assets / GROUP)
    active = " ".join(re.sub(r"#[^\n]*", "", scene).split())
    if "Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ]" not in active or active.count("Transform") != 1:
        raise ValueError("The Mountain B parent is no longer the identity")
    return f'WorldBegin\nInclude "materials.pbrt"\nInclude "{GROUP}"\n'


def assemble(grid, colors, assets):
    # Keep all relative asset paths and all existing instance and prototype IDs.
    scene = json.loads(BASE.read_bytes())
    idx = len(scene["prototypes"])
    if grid is not None:
        if any(Path(p["file"]).stem == NAME for p in scene["prototypes"]):
            raise ValueError("Base scene already contains low growth")
        scene["prototypes"].append({"file": grid.resolve(strict=True).as_posix()})
        scene["instances"].append({"prototype": idx})
    if colors is not None:
        colors = colors.resolve(strict=True)
        with colors.open("rb") as handle:
            magic, count, side, channels = struct.unpack("<4I", handle.read(16))
        if (magic != 0x31504752 or count != 72010 or side not in (1, 2, 4, 8, 16) or channels != 3
                or colors.stat().st_size != 16 + 12 * count * side * side):
            raise ValueError("Invalid Mountain B atlas")
        ground, = (s for s in scene["coast"] if Path(s["file"]).name == "mountainB-terrain.ply")
        # The Ptex face ID is derived from triangle order. Verify that the existing
        # combined file still matches the original six PLYs byte for byte.
        merged = (MOUNTAINS / ground["file"]).resolve(strict=True)
        merge_terrain(assets, merged)
        ground["quadColors"] = colors.name if colors.parent == MOUNTAINS.resolve(strict=True) else colors.as_posix()
    variant = "growth" if colors is None else "colors" if grid is None else "restored"
    target = MOUNTAINS / f"scene-fern-instances-{variant}.json"
    tmp = target.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(scene, separators=(",", ":"), allow_nan=False))
    tmp.replace(target)
    print(target, len(scene["prototypes"]), "prototypes", len(scene["instances"]), "instances")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", Path.home() / "MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT"))
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--colors", type=Path, help="RGP1 atlas from ridge_colors.py")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--bake-only", action="store_true")
    mode.add_argument("--colors-only", action="store_true", help="Build a terrain-only change for comparisons")
    args = parser.parse_args()
    root = args.root.resolve()
    assets = (args.assets or root / "island/island/pbrt-v4").resolve()
    if args.colors_only:
        if not args.colors:
            parser.error("--colors-only requires --colors")
        assemble(None, args.colors, assets)
        return
    original = root / "grids/isMountainB/isMountainB.bin"
    folder = root / "grids" / NAME
    grid = folder / (NAME + ".bin")
    src = folder / "low-growth.pbrt"
    source = make_input(assets)
    if src.exists() and src.read_text(encoding="utf-8-sig") != source:
        raise ValueError(f"Unexpected existing input {src}")
    if not args.check_only and not grid.with_suffix(".bin.meta").is_file():
        folder.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.write_text(source, encoding="utf-8")
        cmd = list(map(str, [
            BAKER, src, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
            "--grid-layout", *layout(original), "-s", 1024, "-l", 3,
            "--clip-tile-size", 16, "--tile-workers", args.workers, "--threads", args.threads,
            "--clip-backend", "cpu", "--projection-backend", "cpu", "--visibility-bitmask",
            "--max-polygons-per-node", 0, "--clean", "--tile-checkpoints", folder / "checkpoints",
            "--tmp-dir", folder / "scratch", "-o", grid,
        ]))
        (folder / "job.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
        print(" ".join(cmd), flush=True)
        with (folder / "bake.log").open("ab") as log:
            subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    result = check(grid, original, visibility_mask=True)
    result["maskBytes"] = grid.with_suffix(".bin.vbm").stat().st_size
    print(json.dumps(result, indent=2))
    if not args.bake_only and not args.check_only:
        assemble(grid, args.colors, assets)


if __name__ == "__main__":
    main()
