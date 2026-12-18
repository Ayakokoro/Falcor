"""Build the whole-island preset with triangle lava rocks and the MountainB F/G split."""
import argparse
import filecmp
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPLIT = {"isMountainA", "isMountainB", "isCoastline", "isDunesB"}


def load_scene(path, *, scatter_grid=None, omit_lava=False):
    scene = json.loads(path.read_text(encoding="utf-8-sig"))
    prototypes = scene["prototypes"]
    if scene["instances"] != [dict(prototype=i) for i in range(len(prototypes))]:
        raise ValueError(f"Expected one world-space placement per grid in {path}")
    if omit_lava:
        # Drop the voxel entry before checking its files. The triangle version
        # only requires the original PBRT assets, including the second placement.
        names = [Path(item["file"]).stem for item in prototypes]
        if names.count("isLavaRocks") != 1:
            raise ValueError("Expected exactly one isLavaRocks grid in the original island")
        prototypes.pop(names.index("isLavaRocks"))
        scene["instances"] = [dict(prototype=i) for i in range(len(prototypes))]
    if scatter_grid is not None:
        # Replace the mixed beach in place before checking files. Its old
        # voxel data is not needed to assemble the split scene.
        names = [Path(item["file"]).stem for item in prototypes]
        if names.count("isBeach") != 1 or "isBeachScatter" in names:
            raise ValueError("Expected exactly one original beach grid")
        prototypes[names.index("isBeach")] = dict(file=scatter_grid.as_posix())
    for item in prototypes:
        grid = (path.parent / item["file"]).resolve(strict=True)
        for ext in (".bin.meta", ".bin.vmat"):
            grid.with_suffix(ext).resolve(strict=True)
        item["file"] = grid.as_posix()
    return scene


def prepare(root, check_only=False, beach_scatter=False, *, voxel_lava=False):
    root = root.resolve(strict=True)
    target = root / "full-island"
    scatter_grid = root / "grids/isBeachScatter/isBeachScatter.bin" if beach_scatter else None
    baseline = load_scene(root / "hybrid/scene-hybrid.json", scatter_grid=scatter_grid, omit_lava=not voxel_lava)
    scene = load_scene(root / "grids/isMountainBVegetationFG/scene-m1-mountain-b-fg.json")
    if (baseline["ocean"] != scene["ocean"] or len(scene["coast"]) != 4
            or len({Path(s["file"]).resolve(strict=True) for s in scene["coast"]}) != 4):
        raise ValueError("Expected the common ocean and four distinct ground surfaces")
    ocean = Path(scene["ocean"]["directory"])
    for i in (1, 2):
        (ocean / f"osOcean_geometry_{i:05d}.ply").resolve(strict=True)
    if beach_scatter:
        if __package__:
            from .bake_coast_vegetation import check
        else:
            from bake_coast_vegetation import check
        # Keep the original 1024³ scale and all four levels available for adaptive LOD.
        check(scatter_grid, lod_levels=3, expected_depth=10)
        # Both original beach PLYs describe the same sand surface. Draw it once.
        sand = ocean.parent / "isBeach/isBeach_geometry_00001.ply"
        if not filecmp.cmp(sand, sand.with_name("isBeach_geometry_00002.ply"), shallow=False):
            raise ValueError("Expected two identical isBeach sand meshes")
        if any(Path(s["file"]).name.startswith("isBeach_geometry_") or sand.samefile(s["file"])
               for s in scene["coast"]):
            raise ValueError("The input already contains a beach ground surface")
        scene["coast"].append(dict(file=sand.as_posix(), albedo=[0.59, 0.59, 0.61]))
    for name in ("native.pyscene", "native_lights.json", "wide.pyscene", "forest.pyscene", "aerial.pyscene"):
        (root / "hybrid" / name).resolve(strict=True)
    (root / "camera/islandsunVIS-falcor-world.exr").resolve(strict=True)

    original = {Path(x["file"]).stem for x in baseline["prototypes"]}
    if (len(original) != (19 if voxel_lava else 18) or ("isLavaRocks" in original) != voxel_lava
            or not SPLIT <= original or "osOcean" in original):
        raise ValueError("Unexpected set of whole-island land components")
    grids = scene["prototypes"]
    expected = {"isMountainAVegetation", "coarse", *"ABCDEFG", "isDunesBVegetation",
                "isCoastlineVegetation", "isCoastlineVegetation-M1"}
    if len(grids) != 12 or {Path(x["file"]).stem for x in grids} != expected:
        raise ValueError("Expected the M1 preset with the MountainB A-G blocks")
    coarse = next(Path(x["file"]) for x in grids if Path(x["file"]).stem == "coarse")
    if not coarse.samefile(root / "grids/isMountainBVegetationFG/cut/coarse.bin"):
        raise ValueError("Use the coarse grid with all seven holes")
    # Keep M1 indices unchanged for the diagnostic shader. Only append missing
    # top-level placements. The old mixed grids would duplicate the terrain.
    for item in baseline["prototypes"]:
        if Path(item["file"]).stem not in SPLIT:
            scene["instances"].append(dict(prototype=len(grids)))
            grids.append(item)
    if len(grids) != (27 if voxel_lava else 26) or len({Path(item["file"]) for item in grids}) != len(grids):
        raise ValueError("Incomplete or duplicate whole-island grid list")

    files = {}
    if not voxel_lava:
        if __package__:
            from .merge_lava_rocks import LAVA_ALBEDO, lava_rocks_bytes
        else:
            from merge_lava_rocks import LAVA_ALBEDO, lava_rocks_bytes
        lava = target / "lava-rocks.ply"
        if any(Path(s["file"]).name == lava.name or Path(s["file"]).parent.name == "isLavaRocks"
               for s in scene["coast"]):
            raise ValueError("Unexpected lava geometry in the input ground surfaces")
        files[lava.name] = lava_rocks_bytes(ocean.parent)
        # Match the constant reflectance of the project's diffuse PBRT reference.
        scene["coast"].append(dict(file=lava.as_posix(), albedo=LAVA_ALBEDO))

    opener = (HERE / "open_full_island.py").read_bytes()
    # Only relabel the local copy. Keep the manifest hash and the shared subset runner intact.
    runner = (HERE / "open_hybrid.py").read_bytes().replace(b"Moana native subset ", b"Moana full island ")
    # Publish the manifest last. Mogwai may still be opening the previous scene
    # while a long-running scatter bake finishes.
    files.update({"open_hybrid.py": runner, "open_full_island.py": opener, "open_full_m1.py": opener,
                  "scene-full.json": (json.dumps(scene, indent=2) + "\n").encode()})
    if not check_only:
        target.mkdir(exist_ok=True)
    for name, contents in files.items():
        path = target / name
        if check_only:
            if path.read_bytes() != contents:
                raise ValueError(f"Stale file {path}")
        elif not path.is_file() or path.read_bytes() != contents:
            pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            pending.write_bytes(contents)
            pending.replace(path)
    print(f"Verified {len(grids)} voxel grids, {len(scene['coast'])} land surfaces and the ocean")
    print(target / "open_full_island.py")
    print(target / "open_full_m1.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--beach-scatter", action="store_true",
                        help="Use isBeachScatter voxels and the original sand mesh in place of isBeach.bin")
    parser.add_argument("--voxel-lava", action="store_true",
                        help="Restore the old isLavaRocks voxel grid for comparison")
    args = parser.parse_args()
    prepare(args.root, args.check_only, beach_scatter=args.beach_scatter, voxel_lava=args.voxel_lava)
