"""Inspect static GLB objects using the roots of the active scene as object boundaries."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import struct

import numpy as np

from export_voxel_instances import node_matrix, write_json


@dataclass
class ObjectPlacement:
    root: int
    pivot: int
    world: np.ndarray
    # Tuples hold source mesh ID, source node ID, and transform relative to the pivot.
    parts: list

    def kind(self):
        if len(self.parts) > 1:
            return "assembly"
        return "standalone_mesh" if self.root == self.parts[0][1] else "wrapped_single_mesh"

    def exact_signature(self):
        return tuple((mesh, tuple(local.flat)) for mesh, _, local in self.parts)


def read_document(path):
    with path.open("rb") as stream:
        magic, version, total, length, kind = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, total, kind) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError(f"Invalid GLB 2.0 header in {path}")
        return json.loads(stream.read(length))


def collect_object(doc, root):
    nodes = doc["nodes"]
    pivot = root
    world = node_matrix(nodes[pivot])
    # A single-child placement wrapper can be factored entirely into the instance transform.
    while "mesh" not in nodes[pivot] and len(nodes[pivot].get("children", [])) == 1:
        pivot = nodes[pivot]["children"][0]
        world = world @ node_matrix(nodes[pivot])

    parts = []
    pending = [(pivot, np.eye(4))]
    while pending:
        node_id, local = pending.pop()
        node = nodes[node_id]
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            raise ValueError(f"Node {node_id} contains extension-defined instances")
        if "mesh" in node:
            mesh_id = node["mesh"]
            if "skin" in node or any("targets" in p for p in doc["meshes"][mesh_id]["primitives"]):
                raise ValueError(f"Node {node_id} contains deformable geometry")
            parts.append((mesh_id, node_id, local))
        for child in reversed(node.get("children", [])):
            pending.append((child, local @ node_matrix(nodes[child])))

    # Keep traversal order among repeated uses of the same mesh, conservatively testing
    # the corresponding individual transforms even in assemblies that reuse parts.
    parts.sort(key=lambda p: p[0])
    return ObjectPlacement(root, pivot, world, parts)


def mesh_bbox_corners(doc, mesh_id):
    primitives = doc["meshes"][mesh_id]["primitives"]
    positions = [doc["accessors"][p["attributes"]["POSITION"]] for p in primitives]
    lo = np.min([p["min"] for p in positions], axis=0)
    hi = np.max([p["max"] for p in positions], axis=0)
    return np.array([(*point, 1) for point in itertools.product(*zip(lo, hi))]).T


def displacement_bound(a, b, corners):
    """Bound the world-space error when either placement reuses the other's geometry."""
    maximum = 0.0
    for (mesh, _, local_a), (_, _, local_b) in zip(a.parts, b.parts):
        delta = ((local_a - local_b) @ corners[mesh])[:3]
        for world in (a.world, b.world):
            distances = np.linalg.norm(world[:3, :3] @ delta, axis=0)
            maximum = max(maximum, float(distances.max()))
    return maximum


def inspect(doc, tolerance):
    scene_index = doc.get("scene", 0)
    scene = doc["scenes"][scene_index]
    nodes = doc["nodes"]
    families = defaultdict(list)
    excluded = []
    mesh_counts = Counter()
    kinds = Counter()
    part_counts = Counter()
    for root in scene["nodes"]:
        obj = collect_object(doc, root)
        if not obj.parts:
            node = nodes[root]
            excluded.append(dict(root_node=root, name=node.get("name", ""), camera=node.get("camera"),
                                 light=node.get("extensions", {}).get("KHR_lights_punctual", {}).get("light")))
            continue
        meshes = tuple(p[0] for p in obj.parts)
        families[(obj.kind(), meshes)].append(obj)
        mesh_counts.update(meshes)
        kinds[obj.kind()] += 1
        part_counts[len(meshes)] += 1

    corners = {mesh: mesh_bbox_corners(doc, mesh) for mesh in mesh_counts}
    records = []
    exact_total = 0
    for (kind, meshes), objects in families.items():
        signatures = [obj.exact_signature() for obj in objects]
        exact_total += len(set(signatures))
        if len(meshes) == 1 and all(obj.pivot == obj.parts[0][1] for obj in objects):
            # Each matching source mesh is already in its pivot space.
            clusters = [(objects, 0.0)]
        else:
            clusters = []
            for obj in objects:
                for index, (group, previous_max) in enumerate(clusters):
                    error = max(displacement_bound(obj, other, corners) for other in group)
                    if error <= tolerance:
                        group.append(obj)
                        clusters[index] = (group, max(previous_max, error))
                        break
                else:
                    clusters.append(([obj], 0.0))
        for group, maximum in clusters:
            first = group[0]
            records.append(dict(
                name=nodes[first.pivot].get("name", ""), kind=kind, placements=len(group),
                representative_root=dict(node=first.root, name=nodes[first.root].get("name", "")),
                representative_pivot=first.pivot,
                representative_parts=[dict(mesh=mesh, mesh_name=doc["meshes"][mesh].get("name", ""),
                                           node=node, node_name=nodes[node].get("name", ""))
                                      for mesh, node, _ in first.parts],
                root_node_ids=[obj.root for obj in group],
                max_world_displacement_bound=maximum,
            ))

    return dict(
        scene=scene.get("name", ""), active_scene_index=scene_index,
        interpretation="Each geometry-bearing scene root defines one object. A root that contains several independent "
                       "objects will appear here as one assembly. Animated transforms are evaluated at their authored default.",
        comparison="The pivot absorbs single-child wrappers. Candidates share the source mesh IDs and multiplicities. "
                   "For every pair in a group, both world transforms are tested on the eight local bounding-box corners "
                   "of each corresponding mesh. The maximum bounds the displacement of every enclosed source vertex.",
        tolerance_world_units=tolerance, source_root_count=len(scene["nodes"]),
        object_placements=sum(kinds.values()), object_placements_by_kind=kinds,
        source_mesh_prototypes=len(mesh_counts), source_mesh_placements=sum(mesh_counts.values()),
        number_of_objects_by_part_count=dict(sorted(part_counts.items())),
        exact_object_prototypes=exact_total, object_prototypes_at_tolerance=len(records),
        object_prototypes_by_kind=Counter(r["kind"] for r in records),
        max_world_displacement_bound=max((r["max_world_displacement_bound"] for r in records), default=0.0),
        nongeometry_roots=excluded, object_types=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON file. Defaults to standard output.")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="World-space displacement tolerance in scene units.")
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be a finite non-negative value")
    if args.output and args.output.exists() and args.source.samefile(args.output):
        parser.error("Choose an output separate from the input GLB")
    report = inspect(read_document(args.source), args.tolerance)
    source_hash = hashlib.sha256()
    with args.source.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            source_hash.update(block)
    report.update(source=args.source.name, source_bytes=args.source.stat().st_size, source_sha256=source_hash.hexdigest())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
