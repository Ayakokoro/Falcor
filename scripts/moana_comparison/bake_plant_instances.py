"""Fit a local-space voxel prototype for each of seven Moana plant groups."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import re

from bake_dunes_instances import ASSETS, BAKER, FILES, ROOT, bake, save
from plant_instance_sources import plans

WORK = ROOT / "build/moana-plant-instances"
OUT = ROOT / "resource/comparison_bakes/Moana/plant-instances"
BASE = OUT.parent / "isDunesA-split"
SIDES = {
    "isHibiscus": 256, "isHibiscusYoung": 128, "isPandanusA": 256,
    "isGardeniaA": 128, "isBayCedarA1": 128, "isKava": 64, "isIronwoodA1": 512,
}


def fit(item, threads):
    name = item["name"]
    inputs = [ASSETS / "materials.pbrt"]
    for subdir in (ASSETS / name, BAKER.parent / "shaders"):
        inputs.extend(p for p in subdir.rglob("*") if p.suffix.lower() in (".pbrt", ".ply", ".slang"))
    settings = argparse.Namespace(threads=threads, last_input=max(p.stat().st_mtime_ns for p in inputs))
    return bake(dict(item, side=SIDES[name]), settings, work=WORK, out=OUT,
                tile_size=128 if name == "isIronwoodA1" else None)


def reassemble(scene, items, fits):
    """Preserve the other prototypes' IDs, including the DunesB LOD overrides."""
    old_bytes = 0
    by_id = {}
    for row in fits:
        name = row["name"]
        idx, = [i for i, p in enumerate(scene["prototypes"]) if Path(p["file"]).stem == name]
        old = BASE / scene["prototypes"][idx]["file"]
        for ext in FILES:
            p = Path(str(old) + ext)
            if p.is_file():
                old_bytes += p.stat().st_size
        if [p for p in scene["instances"] if p["prototype"] == idx] != [{"prototype": idx}]:
            raise ValueError(f"Expected a single identity placement for {name}")
        scene["prototypes"][idx]["file"] = row["file"]
        by_id[idx] = name
    # Non-plant paths from the split manifest are absolute, but also resolve
    # relative ones when the input manifest has been moved.
    for idx, proto in enumerate(scene["prototypes"]):
        if idx not in by_id:
            proto["file"] = (BASE / proto["file"]).resolve(strict=True).as_posix()
    instances = []
    for obj in scene["instances"]:
        idx = obj["prototype"]
        if idx in by_id:
            instances.extend(dict(prototype=idx, **v) for v in items[by_id[idx]]["placements"])
        else:
            instances.append(obj)
    scene["instances"] = instances
    return old_bytes, {name: idx for idx, name in by_id.items()}


def publish(items, fits):
    if {row["name"] for row in fits} != SIDES.keys():
        raise ValueError("Incomplete set of plant prototypes")
    outputs = {}
    for filename in ("scene-m1.json", "scene-m1-lod0.json"):
        scene = json.loads((BASE / filename).read_text(encoding="utf-8-sig"))
        previous, ids = reassemble(scene, items, fits)
        outputs[filename] = scene
    plants = dict(prototypes=[], instances=[])
    summary = []
    for i, row in enumerate(fits):
        name = row["name"]
        placements = items[name]["placements"]
        plants["prototypes"].append(dict(file=row["file"]))
        plants["instances"].extend(dict(prototype=i, **v) for v in placements)
        text = (WORK / name / "bake.log").read_text(errors="replace")
        if "Voxelization completed" not in text or "masks=0" in text:
            raise ValueError(f"Check incomplete bake log for {name}")
        count = re.search(r"(\d+) total triangles", text)
        info = {k: v for k, v in row.items() if k != "key"}
        if count:
            info["triangles"] = int(count[1])
        summary.append(dict(**info, placements=len(placements), fullSceneID=ids[name]))
    size = sum(row["bytes"] for row in fits)
    outputs["instances.json"] = plants
    outputs["bake-summary.json"] = dict(prototypes=summary, gridBytes=size, oldGridBytes=previous,
                                        lods=4, projectionSamples=1024, placements=len(plants["instances"]))
    for filename, data in outputs.items():
        save(OUT / filename, data)
    print(f"{len(fits)} plants, {len(plants['instances'])} placements, {size/2**20:.2f} MiB "
          f"(previously {previous/2**20:.2f} MiB). Full island has {len(scene['instances'])} placements.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bake-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    items = plans(ASSETS)
    if items.keys() != SIDES.keys():
        raise ValueError("Unexpected plant groups")
    (OUT / "grids").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        fits = list(pool.map(lambda n: fit(items[n], args.threads), SIDES))
    if not args.bake_only:
        publish(items, fits)


if __name__ == "__main__":
    main()
