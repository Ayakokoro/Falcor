"""Bake only isDunesB's five XGen groups on the original 1024³ lattice.

Run with --prepare-only to stage the input, without flags to bake or resume
CPU tiles, or with --check-only to verify a completed grid without writing.
The two soil PLYs are rendered by the triangle pass.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from bake_coast_vegetation import BAKER, check, layout
from merge_dunes_terrain import SOIL_ALBEDO, merge_terrain


NAME = "isDunesBVegetation"
GROUPS = ("xgTreeSkyLine", "xgTreeFill", "xgRoots", "xgTreeSpecific", "xgPandanus")
HERE = Path(__file__).resolve().parent


def active(text):
    return re.sub(r"(?m)#.*$", "", text)


def source_text(assets):
    dunes = assets / "isDunesB"
    entry = (dunes / "isDunesB.pbrt").read_text(encoding="utf-8-sig")
    entry, count = re.subn(r'(?m)^[ \t]*ObjectInstance[ \t]+"isDunesB"[ \t]*$', "", entry)
    if count != 1:
        raise ValueError("Expected one isDunesB soil placement")
    # xgTreeFill imports the BayCedar bonsai placements. These need their
    # object library, without placing the standalone isBayCedarA1 scene.
    source = 'WorldBegin\nInclude "materials.pbrt"\nInclude "isBayCedarA1/objects.pbrt"\n' + entry
    groups = [f"isDunesB/{g}/isDunesB_{g}.pbrt" for g in GROUPS]
    libraries = ["isBayCedarA1/objects.pbrt", "isDunesB/objects.pbrt"]
    includes = re.compile(r'\b(?:Include|Import)\s+"([^"]+)"')
    if includes.findall(active(source)) != ["materials.pbrt", *libraries, *groups]:
        raise ValueError("Unexpected or missing isDunesB vegetation groups")
    if re.search(r"\b(?:ObjectInstance|Shape)\b", active(source)):
        raise ValueError("Unexpected direct geometry in the vegetation entry")
    (assets / "materials.pbrt").resolve(strict=True)

    # Keep the unplaced parent definition in objects.pbrt, as in the original
    # bake. Check all placement files, including nested bonsai imports, once.
    pending = set(libraries + groups)
    visited = set()
    while pending:
        name = pending.pop()
        visited.add(name)
        text = active((assets / name).read_text(encoding="utf-8-sig"))
        if re.search(r'\bObjectInstance\s+"isDunesB"|\bShape\b', text):
            raise ValueError(f"Unexpected terrain or direct shape in {name}")
        for child in set(includes.findall(text)) - visited:
            if child == "isDunesB/isDunesB_geometry.pbrt" and name != "isDunesB/objects.pbrt":
                raise ValueError(f"Unexpected soil include in {name}")
            if child.endswith("_geometry.pbrt"):
                (assets / child).resolve(strict=True)
            else:
                pending.add(child)

    terrain = active((dunes / "isDunesB_geometry.pbrt").read_text(encoding="utf-8-sig"))
    meshes = re.findall(r'Shape\s+"plymesh"\s+"string filename"\s+"([^"]+)"', terrain)
    if meshes != [f"isDunesB/isDunesB_geometry_{i:05d}.ply" for i in (1, 2)]:
        raise ValueError("Expected the two isDunesB soil meshes")
    for mesh, faces in zip(meshes, (6422, 32220)):
        with (assets / mesh).open("rb") as stream:
            header = stream.read(512).split(b"end_header")[0].splitlines()
        if f"element face {faces}".encode() not in header:
            raise ValueError(f"Unexpected face count in {mesh}")
    return source


def write_scene(grid, assets, root, m1=False):
    """Preserve the original M1 files. Give each opaque surface its own albedo."""
    terrain = merge_terrain(assets, grid.parent / "dunes-terrain.ply")
    soil = dict(file=terrain.as_posix(), albedo=SOIL_ALBEDO)
    dunes = dict(file=grid.resolve(strict=True).as_posix(), maxLODLevel=0)
    ocean = (assets / "osOcean").resolve(strict=True)
    if m1:
        src = root / "subset/M1/detail/lambert/hybrid/refined/scene-coast.json"
        scene = json.loads(src.read_text(encoding="utf-8-sig"))
        mountain = json.loads((root / "grids/isMountainAVegetation/scene-mountain-vegetation.json")
                              .read_text(encoding="utf-8-sig"))
        for obj in (scene, mountain):
            if not ocean.samefile(obj["ocean"]["directory"]) or obj["ocean"]["eta"] != 1.1:
                raise ValueError("M1 inputs do not use the same ocean")
        names = [Path(p["file"]).stem for p in scene["prototypes"]]
        if (names.count("isMountainA") != 1 or names.count("isDunesB") != 1
                or "isCoastlineVegetation" not in names or "isCoastline" in names
                or "isMountainAVegetation" in names or NAME in names):
            raise ValueError("Unexpected M1 hybrid input")
        scene["prototypes"][names.index("isMountainA")] = mountain["prototypes"][0]
        scene["prototypes"][names.index("isDunesB")] = dunes
        scene["coast"] = [scene["coast"], mountain["coast"], soil]
        target = "m1_dunes"
    else:
        scene = dict(prototypes=[dunes], instances=[dict(prototype=0)],
                     ocean=dict(directory=ocean.as_posix(), eta=1.1), coast=soil)
        target = "dunes_vegetation"
    for item in scene["prototypes"]:
        for ext in ("", ".vmat", ".meta"):
            Path(item["file"] + ext).resolve(strict=True)
    for item in scene["coast"] if m1 else [soil]:
        Path(item["file"]).resolve(strict=True)
    manifest = grid.parent / ("scene-" + target.replace("_", "-") + ".json")
    manifest.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(HERE / "open_hybrid.py", grid.parent / "open_hybrid.py")
    shutil.copyfile(HERE / "open_dunes_vegetation.py", grid.parent / f"open_{target}.py")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--out", type=Path, help="Separate output directory for the vegetation grid")
    parser.add_argument("--m1", action="store_true", help="Also write the M1 hybrid preset using existing A and coast splits")
    parser.add_argument("--lod-levels", type=int, choices=(0, 3), default=0,
                        help="Extra baked levels. M1 uses only the finest level. Use a separate --out for 3.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve(strict=True)
    grids = args.root.resolve() / "grids"
    original = grids / "isDunesB/isDunesB.bin"
    folder = (args.out or grids / NAME).resolve()
    if folder == original.parent.resolve():
        parser.error("Use a separate output directory to preserve the mixed grid")
    grid = folder / f"{NAME}.bin"
    source = folder / "source.pbrt"
    expected = source_text(assets)
    if source.exists() and source.read_text(encoding="utf-8-sig") != expected:
        raise ValueError(f"Unexpected existing source {source}")
    if not args.check_only and (args.prepare_only or not grid.with_suffix(".bin.meta").exists()):
        command = list(map(str, [
            BAKER, source, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
            "--grid-layout", *layout(original), "-s", 1024, "--lod-levels", args.lod_levels,
            "--clip-tile-size", 8, "--tile-workers", 4, "--threads", 16,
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
        print("Baking vegetation. Progress log", folder / "bake.log", flush=True)
        with (folder / "bake.log").open("ab") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    result = check(grid, original, lod_levels=args.lod_levels)
    if result["levels"][0] >= check(original)["levels"][0]:
        raise ValueError("Expected fewer occupied leaves after excluding the dune surface")
    print(json.dumps(result, indent=2))
    if not args.check_only:
        print(write_scene(grid, assets, grids.parent))
        if args.m1:
            print(write_scene(grid, assets, grids.parent, m1=True))


if __name__ == "__main__":
    main()
