"""Bake mountain trees and combine them with a separate MountainB fern grid."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from bake_dunes_instances import ASSETS, BAKER, ROOT, bake, save
from bake_coast_vegetation import check
from mountain_instance_sources import plans


WORK = ROOT / "build/moana-mountain-instances"
OUT = ROOT / "resource/comparison_bakes/Moana/mountain-instances"
BASE = OUT.parent / "plant-instances"
FERN_GRID = OUT / "grids/isMountainBFerns.bin"
GROUND = {"isMountainA_geometry_00001.ply", "mountainB-terrain.ply"}


def fern_plans():
    """Optional all-instance experiment. Each fern becomes a DXR placement."""
    text = (ASSETS / "isMountainB/objects.pbrt").read_text(encoding="utf-8-sig")
    text = re.sub(r"#[^\n]*", "", text)
    definitions = re.findall(r'ObjectBegin\s+"(xgFern_fern\d+_mod)"\s+Include\s+"([^"]+)"\s+ObjectEnd', text)
    if len(set(name for name, _ in definitions)) != 14:
        raise ValueError("Missing fern library")
    result = {}
    for name, rel in sorted(definitions):
        if rel != f"isMountainB/xgFern/{name}_geometry.pbrt":
            raise ValueError(f"Unexpected geometry for {name}")
        source = f'WorldBegin\nInclude "materials.pbrt"\nInclude "{rel}"\n'
        result[name] = dict(name=name, side=32, source=source)
    return result


def fern_placements(ids):
    # Stream the large PBRT file so over a million matrices do not become
    # resident Python lists. Preserve the original column-major values.
    path = ASSETS / "isMountainB/xgFern/isMountainB_xgFern.pbrt"
    transform = None
    with path.open(encoding="utf-8-sig") as handle:
        for raw in handle:
            line = raw.partition("#")[0].strip()
            if not line or line in ("AttributeBegin", "AttributeEnd"):
                continue
            if line.startswith("ConcatTransform [") and line.endswith("]") and transform is None:
                transform = line.partition("[")[2][:-1].split()
                if len(transform) == 16 and transform[3::4] == ["0", "0", "0", "1"]:
                    continue
            if line.startswith('ObjectInstance "') and line.endswith('"') and transform is not None:
                idx = ids[line.split('"')[1]]
                yield idx, transform
                transform = None
                continue
            raise ValueError(f"Unexpected fern placement: {line}")
    if transform is not None:
        raise ValueError("Incomplete fern placement")


def tree_scene(items, fits):
    prototypes, instances = [], []
    for i, row in enumerate(fits):
        prototypes.append(dict(file=row["file"]))
        instances.extend(dict(prototype=i, transform=p["transform"])
                         for p in items[row["name"]]["placements"])
    if len(prototypes) != 29 or len(instances) != 21467:
        raise ValueError("Missing mountain tree placements")
    return dict(prototypes=prototypes, instances=instances)


def replace_mountains(baseline, replacement):
    """Reuse the nine mountain slots first. Keep every other diagnostic ID."""
    scene = json.loads((BASE / baseline).read_text(encoding="utf-8-sig"))
    prototypes = scene["prototypes"]
    slots = []
    for i, obj in enumerate(prototypes):
        path = (BASE / obj["file"]).resolve(strict=True)
        obj["file"] = path.as_posix()
        if any(part in ("isMountainAVegetation", "isMountainBVegetation", "isMountainBVegetationFG")
               for part in path.parts):
            slots.append(i)
    if len(slots) != 9 or not GROUND.issubset({Path(c["file"]).name for c in scene["coast"]}):
        raise ValueError("Expected both mountain meshes and nine vegetation grids")
    old = [row for row in scene["instances"] if row["prototype"] in slots]
    if old != [dict(prototype=i) for i in slots]:
        raise ValueError("Unexpected original mountain transforms")
    kept = [row for row in scene["instances"] if row["prototype"] not in slots]
    ids = {}
    for i, obj in enumerate(replacement["prototypes"]):
        if i < len(slots):
            idx = slots[i]
            prototypes[idx] = obj.copy()
        else:
            idx = len(prototypes)
            prototypes.append(obj.copy())
        ids[i] = idx
    kept.extend(dict(p, prototype=ids[p["prototype"]]) for p in replacement["instances"])
    scene["instances"] = kept
    return scene, ids


def write_all_instanced(items, fits, ferns, canopy_max_lod=None):
    trees = tree_scene(items, fits)
    scene, _ = replace_mountains("scene-m1.json", trees)
    suffix = ""
    if canopy_max_lod is not None:
        canopy, = [p for p in scene["prototypes"] if Path(p["file"]).stem == "mountain_canopy"]
        canopy["maxLODLevel"] = canopy_max_lod
        suffix = f"-canopy{canopy_max_lod}"
    ids = {}
    for row in ferns:
        ids[row["name"]] = len(scene["prototypes"])
        scene["prototypes"].append(dict(file=row["file"]))
    path = OUT / f"scene-fern-instances{suffix}.json"
    tmp = path.with_suffix(".json.tmp")
    counts = Counter()
    other = scene.pop("instances")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(scene, separators=(",", ":"))[:-1] + ',"instances":[')
        f.write(json.dumps(other, separators=(",", ":"), allow_nan=False)[1:-1])
        for idx, values in fern_placements(ids):
            counts[idx] += 1
            f.write(',\n{"prototype":%d,"transform":[%s]}' % (idx, ",".join(values)))
        f.write("]}\n")
    if set(counts) != set(ids.values()) or counts.total() != 1114078:
        raise ValueError("Incomplete fern placement list")
    tmp.replace(path)
    print(path, len(scene["prototypes"]), "prototypes", len(other)+counts.total(), "instances")


def publish(items, fits):
    fern = check(FERN_GRID)
    # check() reports geometry + materials. The per-tree totals include metadata as well.
    fern["bytes"] += FERN_GRID.with_suffix(".bin.meta").stat().st_size
    mountains = tree_scene(items, fits)
    mountains["instances"].append(dict(prototype=len(fits)))
    mountains["prototypes"].append(dict(file=FERN_GRID.relative_to(OUT).as_posix()))
    full, ids = replace_mountains("scene-m1.json", mountains)
    locked, _ = replace_mountains("scene-m1-lod0.json", mountains)
    surfaces = [s for s in full["coast"] if Path(s["file"]).name in GROUND]
    subset = dict(**mountains, coast=surfaces, ocean=full["ocean"])
    summary = []
    for i, row in enumerate(fits):
        obj = items[row["name"]]
        data = {k: v for k, v in row.items() if k != "key"}
        log = (WORK / row["name"] / "bake.log").read_text(errors="replace")
        triangles = int(re.search(r"(\d+) total triangles", log)[1])
        summary.append(dict(**data, triangles=triangles, fullSceneID=ids[i],
                            placements=len(obj["placements"]),
                            byMountain=Counter(p["mountain"] for p in obj["placements"])))
    report = dict(trees=summary, fern=fern, fernID=ids[len(fits)], lods=4, projectionSamples=1024,
                  gridBytes=sum(r["bytes"] for r in fits) + fern["bytes"])
    for filename, obj in (("bake-summary.json", report), ("instances.json", mountains),
                          ("scene-mountains.json", subset), ("scene-m1-lod0.json", locked),
                          ("scene-m1.json", full)):
        save(OUT / filename, obj)
    print(OUT, len(full["prototypes"]), "prototypes", len(full["instances"]), "instances")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trees-only", action="store_true", help="Do not assemble the island yet")
    mode.add_argument("--fern-instances", action="store_true", help="Use 14 fern prototypes instead of an aggregate")
    parser.add_argument("--canopy-max-lod", type=int, choices=range(4),
                        help="Write a separate all-instance scene with a coarsest tree canopy level")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.canopy_max_lod is not None and not args.fern_instances:
        parser.error("--canopy-max-lod requires --fern-instances")
    items = plans(ASSETS)
    (OUT / "grids").mkdir(parents=True, exist_ok=True)
    inputs = [ASSETS / "materials.pbrt"]
    for folder in (ASSETS / "isMountainA", ASSETS / "isMountainB", BAKER.parent / "shaders"):
        inputs.extend(p for p in folder.rglob("*") if p.suffix.lower() in (".pbrt", ".ply", ".slang"))
    args.last_input = max(f.stat().st_mtime_ns for f in inputs)
    def fit(item):
        return bake(item, args, work=WORK, out=OUT)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        fits = list(pool.map(fit, items.values()))
        if args.fern_instances:
            ferns = list(pool.map(fit, fern_plans().values()))
            write_all_instanced(items, fits, ferns, args.canopy_max_lod)
        elif not args.trees_only:
            if not FERN_GRID.with_suffix(".bin.meta").is_file():
                raise FileNotFoundError("Run bake_mountain_ferns.py before assembling the island")
            publish(items, fits)


if __name__ == "__main__":
    main()
