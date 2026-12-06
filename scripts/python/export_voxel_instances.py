"""Place previously baked mesh_NNN.bin prototypes using a GLB's active scene."""
import argparse
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


def write_json(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape((4, 4), order="F")
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    rotation = np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])
    transform = np.eye(4)
    transform[:3, :3] = rotation @ np.diag(node.get("scale", [1, 1, 1]))
    transform[:3, 3] = node.get("translation", [0, 0, 0])
    return transform


def read_instances(source, prototype_indices=None):
    with source.open("rb") as f:
        magic, version, total, size, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, total, kind) != (b"glTF", 2, source.stat().st_size, b"JSON"):
            raise ValueError(f"Invalid GLB 2.0 file: {source}")
        doc = json.loads(f.read(size))
    instances = []

    def visit(index, parent):
        node = doc["nodes"][index]
        world = parent @ node_matrix(node)
        if "mesh" in node:
            if "skin" in node or "weights" in node or any("targets" in p for p in doc["meshes"][node["mesh"]]["primitives"]):
                raise ValueError("Per-mesh static voxel grids require rigid mesh geometry")
            mesh = node["mesh"]
            prototype = mesh if prototype_indices is None else prototype_indices[mesh]
            instances.append(dict(prototype=prototype, transform=world.flatten(order="F").tolist()))
        for child in node.get("children", []):
            visit(child, world)

    for index in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(index, np.eye(4))
    return instances


def export(source, grids, output):
    instances = read_instances(source)
    if not instances:
        raise ValueError("The active GLB scene has no mesh instances")
    source_indices = sorted({i["prototype"] for i in instances})
    indices = {mesh: i for i, mesh in enumerate(source_indices)}
    prototypes = []
    for mesh in source_indices:
        grid = grids/f"mesh_{mesh:03d}.bin"
        if not grid.is_file():
            raise FileNotFoundError(f"Missing voxel prototype for source mesh {mesh}: {grid}")
        prototypes.append({"file": Path(os.path.relpath(grid, output.parent)).as_posix()})
    for instance in instances:
        instance["prototype"] = indices[instance["prototype"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {"prototypes": prototypes, "instances": instances})
    print(f"{len(prototypes)} prototypes, {len(instances)} instances: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original GLB with the instance transforms")
    parser.add_argument("grids", type=Path, help="Directory containing mesh_NNN.bin in each mesh's local space")
    parser.add_argument("output", type=Path, help="Destination JSON manifest")
    args = parser.parse_args()
    export(args.source.resolve(), args.grids.resolve(), args.output.resolve())
