"""Split the three soil meshes out of isDunesA, preserving its original lattice."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from bake_coast_vegetation import BAKER, REPO, check, layout
from split_dunes_a_terrain import SURFACES, FACE_COUNTS, build_terrain

ROOT = Path(os.getenv("MOANA_GRIDS", Path.home() / "MoanaVoxelBakes"))
ASSETS = Path(os.getenv("MOANA_PBRT", ROOT / "island/island/pbrt-v4"))
OLD = ROOT / "grids/isDunesA/isDunesA.bin"
WORK = REPO / "build/moana-dunes-a"
OUT = REPO / "resource/comparison_bakes/Moana/isDunesA-split"
GRID = OUT / "isDunesAVegetation.bin"


def vegetation_source():
    folder = ASSETS / "isDunesA"
    entry = (folder / "isDunesA.pbrt").read_text(encoding="utf-8-sig")
    library = (folder / "objects.pbrt").read_text(encoding="utf-8-sig")
    geo = (folder / "isDunesA_geometry.pbrt").read_text(encoding="utf-8-sig")
    # The main object contains both ground and 752 individual root meshes.
    # Keep the original root blocks, including their material bindings.
    soil = dict(zip(("dirt0001_geo", "dirt0002_geo", "topsoil0001_geo"), SURFACES))
    blocks = re.split(r'(?m)(?=^# Name ")', geo)
    kept = [blocks[0]]
    removed = set()
    for block in blocks[1:]:
        name = re.match(r'# Name "([^"]+)"', block)[1]
        if name in soil:
            path = f'isDunesA/{soil[name]}'
            if f'"{path}"' not in block or block.count('Shape "') != 1 or name in removed:
                raise ValueError(f"Unexpected terrain geometry in {name}")
            removed.add(name)
        else:
            kept.append(block)
    roots = "".join(kept)
    if removed != set(soil) or roots.count('Shape "') != 752 or any(p in roots for p in SURFACES):
        raise ValueError("Unexpected isDunesA root/terrain split")
    main = 'Include "isDunesA/isDunesA_geometry.pbrt"'
    objects = 'Include "isDunesA/objects.pbrt"'
    if library.count(main) != 1 or entry.count(objects) != 1 or entry.count('Include "isDunesA/xg') != 6:
        raise ValueError("Unexpected isDunesA object library or XGen placements")
    return 'WorldBegin\nInclude "materials.pbrt"\n' + entry.replace(objects, library.replace(main, roots))


def save(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def bake():
    src = WORK / "vegetation.pbrt"
    expected = vegetation_source()
    if src.exists() and src.read_text(encoding="utf-8") != expected:
        raise ValueError("The existing tile run has a different source")
    if not src.exists():
        src.write_text(expected, encoding="utf-8")
    cmd = list(map(str, [
        BAKER, src, "--pbrt-root", ASSETS, "--pbrt-diffuse-fallback",
        "--grid-layout", *layout(OLD), "-s", 1024, "--lod-levels", 3,
        "--clip-tile-size", 32, "--tile-workers", 4, "--threads", 16,
        "--max-polygons-per-node", 0, "--no-visibility-bitmask",
        "--clip-backend", "cpu", "--projection-backend", "cpu", "--clean",
        "--tile-checkpoints", WORK / "checkpoints", "--tmp-dir", WORK / "scratch", "-o", GRID,
    ]))
    save(WORK / "command.json", cmd)
    with (WORK / "bake.log").open("wb") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def publish(result):
    if (WORK / "vegetation.pbrt").read_text(encoding="utf-8") != vegetation_source():
        raise ValueError("Current vegetation source differs from the baked input")
    terrain = build_terrain(ASSETS, OUT)
    parent = OUT.parent / "isDunesB-instances"
    manifests = {}
    for filename in ("scene-m1.json", "scene-m1-lod0.json"):
        scene = json.loads((parent / filename).read_text(encoding="utf-8-sig"))
        # Only A changes. Preserve all placements and per-prototype LOD limits.
        a, = [i for i, p in enumerate(scene["prototypes"]) if Path(p["file"]).name == OLD.name]
        if [p for p in scene["instances"] if p["prototype"] == a] != [{"prototype": a}]:
            raise ValueError("Expected a single identity placement for isDunesA")
        if any(Path(p["file"]).name in (*SURFACES, "dunes-a-terrain.ply") for p in scene["coast"]):
            raise ValueError("Dunes A terrain is already present")
        for i, proto in enumerate(scene["prototypes"]):
            path = GRID if i == a else parent / proto["file"]
            proto["file"] = path.resolve(strict=True).as_posix()
            for ext in (".meta", ".vmat"):
                Path(str(path) + ext).resolve(strict=True)
        scene["coast"].extend(terrain)
        manifests[filename] = scene
    manifests["scene-dunes-a.json"] = dict(
        prototypes=[dict(file=GRID.name)], instances=[dict(prototype=0)],
        coast=terrain, ocean=scene["ocean"])
    for name, data in manifests.items():
        save(OUT / name, data)
    save(OUT / "bake-summary.json", dict(**result, terrain=terrain, terrainFaces=sum(FACE_COUNTS),
                                        removedMeshes=SURFACES, oldGridBytes=check(OLD)["bytes"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bake-only", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not GRID.with_suffix(".bin.meta").exists():
        bake()
    result = check(GRID, OLD)
    if result["levels"][0] >= check(OLD)["levels"][0]:
        raise ValueError("Expected fewer occupied leaves after removing terrain")
    print(json.dumps(result, indent=2))
    if not args.bake_only:
        publish(result)


if __name__ == "__main__":
    main()
