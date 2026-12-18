"""Read-only checks for the two Moana mountain replacements and their PBRT transforms."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re

import numpy as np

if __package__:
    from .mountain_b.verify import Grid
    from .verify_plant_instances import BASE, PBRT, read_scene, require, verify_grid
else:
    from mountain_b.verify import Grid
    from verify_plant_instances import BASE, PBRT, read_scene, require, verify_grid


FERNS = "isMountainBFerns"
MESHES = {"isMountainA_geometry_00001.ply", "mountainB-terrain.ply"}
OLD_STEMS = {"isMountainAVegetation", "coarse", *"ABCDEFG"}
IDENTITY = tuple(np.eye(4).ravel())


def placements(assets):
    """Read active Includes rather than taking the placement list from the bake."""
    matrices = defaultdict(list)
    for mountain, tree_count in (("isMountainA", 1044), ("isMountainB", 20423)):
        folder = assets / mountain
        top = (folder / f"{mountain}.pbrt").read_text(encoding="utf-8-sig")
        top = re.sub(r"#[^\n]*", "", top)
        xf, = re.findall(r'\bTransform\s*\[([^\]]+)\]', top)
        require(tuple(map(float, xf.split())) == IDENTITY, f"{mountain}: non-identity parent")
        count = 0
        groups = re.findall(r'Include\s+"([^"]+)"', top)
        for group in groups:
            path = assets / group
            if path.name == "objects.pbrt" or path.parent.name == "xgFern":
                continue
            src = re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8-sig"))
            records = re.findall(r'ConcatTransform\s*\[([^\]]+)\]\s*ObjectInstance\s+"([^"]+)"', src)
            require(records and len(records) == src.count("ObjectInstance") == src.count("ConcatTransform"),
                    f"{group}: unexpected PBRT statements")
            count += len(records)
            for values, obj in records:
                if re.fullmatch(r"xgFoliage(?:A|Ad|B|C)_treeMadronaBaked_canopyOnly_lo(?:-B)?", obj):
                    name = "mountain_canopy"
                elif obj == "xgBreadFruit_archiveBreadFruitBaked":
                    name = "mountain_breadfruit"
                else:
                    require(re.fullmatch(r"xgCocoPalms_isPalmRig\d*(?:-B)?", obj)
                            and obj.endswith("-B") == (mountain == "isMountainB"), f"Unexpected palm {obj}")
                    name = obj
                matrices[name].append(tuple(map(float, values.split())))
        require(count == tree_count, f"{mountain}: got {count} tree placements")

    require(len(matrices) == 29 and len(matrices["mountain_canopy"]) == 20771
            and len(matrices["mountain_breadfruit"]) == 74, "Incorrect shared tree counts")
    # The manifest stores PBRT's original 16 column-major values without transposing.
    transforms = np.array([m for group in matrices.values() for m in group])
    require(transforms.shape == (21467, 16) and np.isfinite(transforms).all()
            and np.all(transforms[:, 3::4] == [0, 0, 0, 1])
            and np.all(np.linalg.det(transforms.reshape(-1, 4, 4)) != 0), "Invalid PBRT transforms")
    matrices[FERNS] = [()]  # All fern transforms are baked into a single world grid.
    return matrices


def baseline(filename):
    other, old, old_draws = read_scene(BASE / "plant-instances" / filename)
    remove = [key for key in old if key[0].stem in OLD_STEMS]
    require({p.stem for p, _ in remove} == OLD_STEMS and len(remove) == 9, "Unexpected mountain grids")
    for key in remove:
        require(old[key] == old_draws[(*key, ())] == 1, f"Unexpected placement for {key}")
        del old[key]
        del old_draws[(*key, ())]
    return other, old, old_draws


def check_scenes(folder, matrices):
    paths = {name: (folder / "grids" / f"{name}.bin").resolve(strict=True) for name in matrices}
    prototypes = Counter((path, None) for path in paths.values())
    draws = Counter((paths[name], None, m) for name, transforms in matrices.items() for m in transforms)

    def check(filename, expected, grids, placements):
        extra, actual, instances = read_scene(folder / filename)
        require(extra == expected, f"{filename}: incorrect terrain, ocean or other scene data")
        require(actual == grids, f"{filename}: incorrect prototype files or LOD limits")
        if instances != placements:
            raise ValueError(f"{filename}: bad placement, missing "
                             f"{next(iter(placements - instances), None)}, extra {next(iter(instances - placements), None)}")
        print(f"{filename}: {actual.total()} prototypes, {instances.total()} placements, 21467 tree matrices matched")

    for filename in ("scene-m1.json", "scene-m1-lod0.json"):
        other, old, old_draws = baseline(filename)
        check(filename, other, old + prototypes, old_draws + draws)
    terrain = [surface for surface in other["coast"] if Path(surface["file"]).name in MESHES]
    require(len(terrain) == 2 and all(Path(s["file"]).is_file() for s in terrain), "Missing mountain terrain")
    check("scene-mountains.json", dict(coast=terrain, ocean=other["ocean"]), prototypes, draws)
    check("instances.json", {}, prototypes, draws)
    return paths


def fern_transforms(assets):
    path = assets / "isMountainB/xgFern/isMountainB_xgFern.pbrt"
    with path.open(encoding="utf-8-sig") as stream:
        # Check each complete block independently, including object binding.
        tokens = (s.partition("#")[0].strip() for s in stream)
        lines = (s for s in tokens if s)
        block = re.compile(r'ConcatTransform\s*\[([^\]]+)\]\s*ObjectInstance "(xgFern_fern\d{4}_mod)"')
        for start in lines:
            mapping = block.fullmatch(next(lines, "") + " " + next(lines, ""))
            if start != "AttributeBegin" or not mapping or next(lines, "") != "AttributeEnd":
                raise ValueError(f"Unexpected fern block in {path}")
            yield mapping[2], list(map(float, mapping[1].split()))


def check_instanced_ferns(path, assets, matrices, canopy_max_lod=None):
    """Validate the large alternative scene without loading 1.1 million dicts."""
    folder = path.parent
    trees = {name: xf for name, xf in matrices.items() if name != FERNS}
    ferns = {f"xgFern_fern{i:04d}_mod" for i in range(1, 15)}
    other, prototypes, draws = baseline("scene-m1.json")
    paths = {name: (folder / "grids" / f"{name}.bin").resolve(strict=True)
             for name in sorted(trees.keys() | ferns)}
    expected = {n: (p, canopy_max_lod if n == "mountain_canopy" else None) for n, p in paths.items()}
    prototypes.update(expected.values())
    draws.update((*expected[n], m) for n, xf in trees.items() for m in xf)
    with path.open(encoding="utf-8-sig") as stream:
        # The writer emits all non-fern placements on line one, then one fern per line.
        head = stream.readline().rstrip()
        require(head.endswith(","), "Missing fern list")
        scene = json.loads(head[:-1] + "]}")
        keys = [((folder / p["file"]).resolve(strict=True), p.get("maxLODLevel"))
                for p in scene.pop("prototypes")]
        actual = Counter()
        for item in scene.pop("instances"):
            i = item["prototype"]
            require(type(i) is int and 0 <= i < len(keys), "Invalid non-fern placement index")
            actual[(*keys[i], tuple(item.get("transform", ())))] += 1
        require(scene == other and Counter(keys) == prototypes and actual == draws,
                "Changed terrain, ocean, prototypes, LODs or non-fern placements")
        counts = Counter()
        for k, ((name, values), line) in enumerate(zip(fern_transforms(assets), stream, strict=True), 1):
            suffix = "]}" if k == 1114078 else ","
            line = line.rstrip()
            if not line.endswith(suffix):
                raise ValueError(f"Unexpected fern list delimiter at {k}")
            item = json.loads(line[:-len(suffix)])
            i = item["prototype"]
            if not (type(i) is int and 0 <= i < len(keys) and keys[i] == (paths[name], None)
                    and len(values) == 16 and values[3::4] == [0, 0, 0, 1] and item["transform"] == values):
                raise ValueError(f"Incorrect {name} matrix or prototype at fern {k}")
            counts[name] += 1
    require(counts.total() == 1114078 and set(counts) == ferns, "Unexpected fern count")
    print(f"{path.name}: {len(keys)} prototypes, {draws.total()+counts.total()} placements, "
          "21467 tree and 1114078 fern matrices matched", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", PBRT))
    parser.add_argument("--folder", type=Path, default=BASE / "mountain-instances")
    parser.add_argument("--instanced-ferns", type=Path, metavar="FILE",
                        help="Check the streamed scene with individual fern placements instead")
    parser.add_argument("--fnv", action="store_true", help="Recompute geometry and visibility fingerprints")
    parser.add_argument("--canopy-max-lod", type=int, choices=range(4), help="Expected canopy LOD limit")
    args = parser.parse_args()
    if args.canopy_max_lod is not None and not args.instanced_ferns:
        parser.error("--canopy-max-lod requires --instanced-ferns")
    matrices = placements(args.assets)
    if args.instanced_ferns:
        paths = check_instanced_ferns(args.instanced_ferns, args.assets, matrices, args.canopy_max_lod)
    else:
        paths = check_scenes(args.folder, matrices)
    for name, path in paths.items():
        if name == FERNS:
            # Reuse the mask-free validator, with the original 1024 lattice and no fine-grid cutouts.
            require(not Path(str(path) + ".vbm").exists(), "Unexpected fern visibility file")
            grid = Grid(path, "coarse", levels=3, verify_fnv=args.fnv, boxes={})
            print(f"{path.name}: 1024^3, {grid.report['payloads']:,} payloads, 4 LODs")
        else:
            side = {"xgFern": 32, "xgCocoPalms": 256, "mountain": 128}[name.split("_", 1)[0]]
            verify_grid(path, side, args.fnv)


if __name__ == "__main__":
    main()
