"""Split the existing M1 MountainB grids into vegetation and triangle terrain.

The incremental CPU pass needs the original M1 coarse grid with A-E cut out
and its five refined grids. The vegetation-only PBRT entry is also suitable
for an independent occupancy check.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from bake_coast_vegetation import REPO, check
from merge_mountain_b_terrain import MOUNTAIN_ALBEDO, merge_terrain


NAME = "isMountainBVegetation"
HERE = Path(__file__).resolve().parent
BUILD = REPO / "build/moana-mountainb-bake"
DEPTH = {"coarse": 10, "A": 9, "B": 9, "C": 8, "D": 7, "E": 7}
GROUPS = {
    "xgFoliageB": 1625, "xgFoliageC": 740, "xgFoliageA": 6184, "xgFoliageAd": 11287,
    "xgBreadFruit": 72, "xgCocoPalms": 515, "xgFern": 1114078,
}


def active(text):
    return re.sub(r"(?m)#.*$", "", text)


def check_placements(path, group, definitions):
    # Stream the large fern file. Keep all original placement transforms in PBRT.
    placements = transforms = 0
    with path.open("rb") as stream:
        for raw in stream:
            line = raw.strip()
            if not line or line.startswith(b"#") or line in (b"AttributeBegin", b"AttributeEnd"):
                continue
            if line.startswith(b"ConcatTransform "):
                transforms += 1
            elif line.startswith(b'ObjectInstance "'):
                name = line.split(b'"')[1].decode("utf-8")
                if name not in definitions or not name.startswith(group + "_"):
                    raise ValueError(f"Unexpected or undefined {name} in {path}")
                placements += 1
            else:
                raise ValueError(f"Unexpected placement statement in {path}: {line[:80]!r}")
    if placements != GROUPS[group] or transforms != placements:
        raise ValueError(f"{group}: found {placements} placements and {transforms} transforms")


def source_text(assets):
    assets = Path(assets)
    (assets / "materials.pbrt").resolve(strict=True)
    # B's breadfruit placements refer to the unsuffixed object from A.
    # Load A's material declarations and library but do not place A's geometry.
    a = (assets / "isMountainA/isMountainA.pbrt").read_text(encoding="utf-8-sig")
    prefix, marker, _ = a.partition("AttributeBegin")
    if not marker or re.findall(r'MakeNamedMaterial\s+"([^"]+)"', active(prefix)) != [
        "isMountainA:breadFruitDiffuse", "isMountainA:frondsDiffuse", "isMountainA:leavesOnHillsideDiffuse"
    ]:
        raise ValueError("Missing MountainA vegetation materials")
    b = (assets / "isMountainB/isMountainB.pbrt").read_text(encoding="utf-8-sig")
    b, removed = re.subn(r'(?m)^[ \t]*ObjectInstance[ \t]+"isMountainB"[ \t]*$', "", b)
    if removed != 1:
        raise ValueError("Expected one MountainB terrain placement")
    source = ('WorldBegin\nInclude "materials.pbrt"\n' + prefix.rstrip()
              + '\nInclude "isMountainA/objects.pbrt"\n' + b)
    libraries = ["isMountainA/objects.pbrt", "isMountainB/objects.pbrt"]
    groups = [f"isMountainB/{g}/isMountainB_{g}.pbrt" for g in GROUPS]
    includes = re.compile(r'\b(?:Include|Import)\s+"([^"]+)"')
    if (includes.findall(active(source)) != ["materials.pbrt", *libraries, *groups]
            or re.search(r"\b(?:ObjectInstance|Shape)\b", active(source))):
        raise ValueError("Unexpected MountainB geometry or vegetation group selection")
    definitions = set()
    for library in libraries:
        text = active((assets / library).read_text(encoding="utf-8-sig"))
        definitions.update(re.findall(r'ObjectBegin\s+"([^"]+)"', text))
        for geometry in includes.findall(text):
            (assets / geometry).resolve(strict=True)
    for group, entry in zip(GROUPS, groups):
        check_placements(assets / entry, group, definitions)
    return source


def original_grids(root):
    yield "coarse", root / "refined/M1-corner/coarse/isMountainB.bin"
    for tag in "ABCDE":
        parent = "M1-AB" if tag in "AB" else "M1-corner"
        yield tag, root / f"refined/{parent}/{tag}/mountainB-{tag}.bin"


def presets(root, assets, folder, terrain):
    """Preserve prototype indices so the before/after first-hit maps agree."""
    base = root / "grids/isDunesBVegetation/scene-m1-dunes.json"
    scene = json.loads(base.read_text(encoding="utf-8-sig"))
    meshes = scene["coast"]
    paths = [Path(p["file"]).resolve(strict=True) for p in scene["prototypes"]]
    if (len(paths) != 10 or len(set(paths)) != 10 or not isinstance(meshes, list) or len(meshes) != 3
            or scene["instances"] != [dict(prototype=i) for i in range(len(paths))]
            or scene["ocean"]["eta"] != 1.1 or not (assets / "osOcean").samefile(scene["ocean"]["directory"])):
        raise ValueError(f"Unexpected M1 scene layout in {base}")

    vegetation = []
    for tag, old in original_grids(root):
        grid = folder / f"{tag}.bin"
        before = check(old, expected_depth=DEPTH[tag])
        after = check(grid, old, lod_levels=0, expected_depth=DEPTH[tag])
        if not 0 < after["payloads"] <= before["levels"][0]:
            raise ValueError(f"Unexpected occupied leaf count in {grid}")
        print(f"{tag}  {before['levels'][0]} -> {after['payloads']} leaves, {after['bytes']:,} bytes")
        prototype = dict(file=grid.as_posix(), maxLODLevel=0)
        scene["prototypes"][paths.index(old.resolve(strict=True))] = prototype
        vegetation.append(prototype)

    surface = dict(file=terrain.as_posix(), albedo=list(MOUNTAIN_ALBEDO))
    meshes.append(surface)
    for item in meshes:
        Path(item["file"]).resolve(strict=True)
    for p in scene["prototypes"]:
        for suffix in ("", ".meta", ".vmat"):
            Path(p["file"] + suffix).resolve(strict=True)
    solo = dict(prototypes=vegetation, instances=[dict(prototype=i) for i in range(len(vegetation))],
                ocean=scene["ocean"], coast=surface)
    return {"mountain_b_vegetation": solo, "m1_mountain_b": scene}


def install(folder, scenes, check_only):
    files = {"open_hybrid.py": (HERE / "open_hybrid.py").read_bytes()}
    for name, scene in scenes.items():
        files[f"open_{name}.py"] = (HERE / "open_mountain_b_vegetation.py").read_bytes()
        files["scene-" + name.replace("_", "-") + ".json"] = (json.dumps(scene, indent=2) + "\n").encode()
    for name, data in files.items():
        target = folder / name
        if check_only:
            if target.read_bytes() != data:
                raise ValueError(f"Stale preset {target}")
        else:
            target.write_bytes(data)
        if name.endswith(".json"):
            print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Generate only the vegetation PBRT and terrain PLY")
    mode.add_argument("--check-only", action="store_true", help="Verify the existing grids and presets without writing")
    mode.add_argument("--bake", action="store_true", help="Run mountain_b/split.cpp on missing blocks before assembly")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    assets = args.assets.resolve(strict=True)
    folder = (args.out or root / "grids" / NAME).resolve()
    original = root / "grids/isMountainB/source.pbrt"
    if folder == original.parent.resolve():
        parser.error("Use a separate output folder to preserve the mixed grid")
    source = folder / "source.pbrt"
    expected = source_text(assets)
    if source.exists() or args.check_only:
        if source.read_text(encoding="utf-8-sig") != expected:
            raise ValueError(f"Refusing to replace a different input at {source}")
    else:
        folder.mkdir(exist_ok=True, parents=True)
        with source.open("x", encoding="utf-8") as stream:
            stream.write(expected)
    terrain = folder / "mountainB-terrain.ply"
    if args.check_only:
        terrain.resolve(strict=True)
    merge_terrain(assets, terrain)
    if args.prepare_only:
        print(source, terrain, sep="\n")
        return
    if args.bake:
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join([str(REPO / "LargeSceneVoxelization/build/Release"),
                                      str(REPO / "build/windows-ninja-msvc/bin/Release"), env["PATH"]])
        subprocess.run([BUILD / "split.exe", original, assets, root, folder, "all"], env=env, check=True)
    install(folder, presets(root, assets, folder, terrain), args.check_only)


if __name__ == "__main__":
    main()
