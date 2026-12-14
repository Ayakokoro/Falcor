"""Prepare a separate Mogwai entry point with the original Moana water mesh."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile


def prepare(root, ocean):
    root = root.resolve(strict=True)
    ocean = ocean.resolve(strict=True)
    for i in (1, 2):
        (ocean / f"osOcean_geometry_{i:05d}.ply").resolve(strict=True)
    (root / "camera/cloudy-sunset_4K-falcor-world.exr").resolve(strict=True)
    scene = json.loads((root / "scene.json").read_text(encoding="utf-8-sig"))
    prototypes = []
    remap = {}
    for i, item in enumerate(scene["prototypes"]):
        path = root / item["file"]
        if path.name.lower() == "osocean.bin":
            continue
        path.with_suffix(path.suffix + ".vmat").resolve(strict=True)
        remap[i] = len(prototypes)
        prototypes.append(dict(item, file=path.resolve(strict=True).as_posix()))
    instances = []
    for inst in scene["instances"]:
        i = inst["prototype"]
        if not 0 <= i < len(scene["prototypes"]):
            raise ValueError(f"Unknown prototype {i}")
        if i in remap:
            instances.append(dict(inst, prototype=remap[i]))
    if not instances:
        raise ValueError("The hybrid scene needs at least one voxel instance.")
    scene.update(prototypes=prototypes, instances=instances, ocean={"directory": ocean.as_posix(), "eta": 1.1})
    folder = root / "hybrid"
    folder.mkdir(exist_ok=True)
    (folder / "scene-hybrid.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    for name in ("open_hybrid.py", "aerial.pyscene", "open_wide.py", "wide.pyscene", "open_forest.py", "forest.pyscene",
                 "open_native.py", "native.pyscene", "native_lights.json"):
        copyfile(Path(__file__).with_name(name), folder / name)
    print(f"{len(prototypes)} voxel prototypes, {len(instances)} placements, 2 ocean meshes")
    print(folder / "open_hybrid.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--ocean", type=Path, default="E:/syc/island/island/pbrt-v4/osOcean")
    args = parser.parse_args()
    prepare(args.root, args.ocean)
