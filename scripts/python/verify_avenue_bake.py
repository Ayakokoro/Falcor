"""Read-only validation for the building-only Avenue bake.

    python -B scripts/python/verify_avenue_bake.py

Use --quick to skip only the full .bin and .vbm FNV-1a passes.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import struct

import numpy as np

from export_voxel_instances import read_instances
from inspect_gltf_objects import mesh_bbox_corners, read_document


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Scene/Avenue/Avenue.glb"
MANIFEST = ROOT / "resource/comparison_bakes/Avenue/objects-max256-to32/instances.json"
GROUND = ("Asphalt streets", "Sidewalks and curbs", "White road markings", "Yellow center lines")
BUILDINGS = 90
LODS = 4
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint32)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def placements(entries):
    # Compare at the renderer's float32 precision, preserving multiplicities
    # even if the exporter groups placements by mesh instead of GLB order.
    result = Counter()
    for i, instance in enumerate(entries):
        index = instance["prototype"]
        require(type(index) is int and 0 <= index < BUILDINGS, f"Invalid prototype in instance {i}")
        values = np.asarray(instance["transform"], dtype=np.float32)
        require(values.shape == (16,) and np.isfinite(values).all(), f"Invalid transform {i}")
        matrix = values.reshape(4, 4, order="F")
        require(np.array_equal(matrix[3], (0, 0, 0, 1)) and np.linalg.det(matrix[:3, :3]) != 0,
                f"Non-affine or singular transform {i}")
        result[index, tuple(values)] += 1
    return result


def check_manifest(source, scene):
    doc = read_document(source)
    require(tuple(m["name"] for m in doc["meshes"][BUILDINGS:]) == GROUND,
            "Unexpected Avenue source or ground mesh IDs")
    originals = read_instances(source)
    expected = [p for p in originals if p["prototype"] < BUILDINGS]
    require(len(originals) == 1808 and len(expected) == 1804 and
            {p["prototype"] for p in originals} == set(range(94)), "Unexpected source placements")
    require(len(scene["prototypes"]) == BUILDINGS, "Expected 90 prototypes")
    for i, proto in enumerate(scene["prototypes"]):
        require(proto["file"] == f"grids/object_{i:03d}.bin", f"Unexpected grid path for mesh {i}")
        require(proto.get("maxLODLevel", LODS - 1) >= LODS - 1, f"Prototype {i} suppresses a baked LOD")
    require(placements(expected) == placements(scene["instances"]),
            "Manifest placements differ from the original building IDs or world transforms")
    return [mesh_bbox_corners(doc, i)[:3] for i in range(BUILDINGS)]


def check_tree(nodes, counts, payloads):
    # See VoxelData.h::allocateBakedPayloads. Only the last four BFS
    # levels can have payloads, numbered in the same order as the topology.
    require(np.all(nodes[:-payloads, 2] == 0xffffffff) and
            np.array_equal(nodes[-payloads:, 2], np.arange(payloads, dtype=np.uint32)),
            "Incorrect BFS payload mapping")
    start = 0
    for count, next_count in zip(counts, counts[1:]):
        end = start + count
        masks = nodes[start:end, 1]
        require(np.all((masks > 0) & (masks <= 255)), "Invalid octree child mask")
        child_ends = end + np.cumsum(POPCOUNT[masks])
        require(nodes[start, 0] == end and child_ends[-1] == end + next_count and
                np.array_equal(nodes[start+1:end, 0], child_ends[:-1]), "Invalid BFS child links")
        start = end
    require(not nodes[start:, 1].any(), "Leaf nodes with children")


def fnv64(path):
    # Same byte stream, including the header, as VisibilityMaskFile::Fingerprint.
    result = 14695981039346656037
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            for byte in chunk:
                result = ((result ^ byte) * 1099511628211) & 0xffffffffffffffff
    return result


def check_sidecars(grid, material, mask, depth, payloads, quick):
    with material.open("rb") as stream:
        mat = struct.unpack("<8I4Q4I", stream.read(80))
    with mask.open("rb") as stream:
        bm = struct.unpack("<8I2Q", stream.read(48))
    require(mat[:8] == (0x32544d56, 2, 80, 12, payloads, 8, depth, LODS - 1) and
            mat[12] in (0, 1) and not any(mat[13:]), "Invalid VMT2 header")
    require(bm[:8] == (0x314d4256, 1, 48, 68, 4, 32, payloads, 0), "Invalid VBM1 header")
    require(bm[8:] == mat[8:10] and bm[8] == grid.stat().st_size and
            mat[10] == mask.stat().st_size == 48 + 68 * payloads, "Mismatched companion bindings")
    if not quick:
        require(fnv64(grid) == mat[9] and fnv64(mask) == mat[11], "Geometry or mask FNV mismatch")
    directory = np.memmap(material, mode="r", dtype="<u4", offset=80, shape=(payloads, 3))
    records = np.memmap(mask, mode="r", dtype="<u4", offset=48, shape=(payloads, 17))
    bits = directory[:, 1]
    area = directory[:, 2].view("<f4")
    require(np.isfinite(area).all() and (area >= 0).all(), "Invalid material area")
    require(np.array_equal(records[:, 16] & 255, bits), "Mask and material lobes disagree")
    counts = POPCOUNT[bits]
    require(np.all((records[:, 16] >> 8) < (1 << counts)), "Invalid visibility metadata")
    ends = np.cumsum(counts)
    require(directory[0, 0] == 0 and np.array_equal(directory[1:, 0], ends[:-1]) and
            material.stat().st_size == 80 + 12 * payloads + 44 * int(ends[-1]), "Invalid lobe pool")


def check_grid(job):
    grid, corners, quick = job
    metadata, material, mask = (Path(str(grid) + suffix) for suffix in (".meta", ".vmat", ".vbm"))
    try:
        size = grid.stat().st_size
        with grid.open("rb") as stream:
            header = struct.unpack("<6f3I4xQ3I", stream.read(60))
            origin, pitch = np.array(header[:3]), header[3]
            shape, payloads, depth = header[6:9], header[9], header[-1]
            require(LODS - 1 <= depth <= 8 and shape == (1 << depth,) * 3, "Invalid cubic grid dimensions")
            require(np.isfinite(header[:6]).all() and pitch > 0 and header[3:6] == (pitch,) * 3,
                    "Invalid grid origin or pitch")
            upper = origin + np.array(shape) * pitch
            tol = 8 * np.finfo(np.float32).eps * np.maximum(np.maximum(abs(origin), abs(upper)), pitch)
            lo, hi = corners.min(axis=1), corners.max(axis=1)
            require((origin <= lo + tol).all() and (upper >= hi - tol).all(),
                    "Grid does not enclose local GLB mesh")
            require((np.abs((origin + upper) - (lo + hi)) <= 2 * tol).all(),
                    "Grid is not centered on its source mesh")
            counts = struct.unpack(f"<{depth+1}I", stream.read(4 * (depth+1)))
            require(counts[0] == 1 and min(counts) > 0 and sum(counts[-LODS:]) == payloads and
                    size == stream.tell() + sum(counts) * 12 + payloads * 176, "Invalid four-level grid")
            nodes = np.fromfile(stream, dtype="<u4", count=3 * sum(counts)).reshape(-1, 3)
            check_tree(nodes, counts, payloads)
        meta = dict(line.split("=", 1) for line in metadata.read_text(encoding="utf-8-sig").splitlines() if line)
        fields = dict(format="FalcorVoxelization", version=4, maxDepth=depth, generatedLodLevels=LODS-1,
                      projectionEncoding="octahedral", projectionResolution=4, lodMode="brute-force",
                      totalNodes=sum(counts), binarySize=size)
        require(all(meta.get(k) == str(v) for k, v in fields.items()), "Mismatched .meta")
        check_sidecars(grid, material, mask, depth, payloads, quick)
        return max(shape), payloads, sum(p.stat().st_size for p in (grid, metadata, material, mask))
    except (OSError, ValueError, struct.error) as e:
        raise ValueError(f"{grid}: {e}") from e


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--quick", action="store_true", help="Skip recalculating FNV-1a hashes")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel grid checks, use 1 to run in-process")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    scene = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    boxes = check_manifest(args.source, scene)
    jobs = [(args.manifest.parent / proto["file"], box, args.quick)
            for proto, box in zip(scene["prototypes"], boxes)]
    if args.jobs == 1:
        stats = list(map(check_grid, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            stats = list(pool.map(check_grid, jobs))
    sizes, payloads, byte_counts = zip(*stats)
    require(max(sizes) == 256, "No prototype reached 256 cells")
    print(f"Avenue OK: {len(stats)} building grids, {len(scene['instances'])} placements, "
          f"ground 90-93 excluded, {LODS} LODs, max-side counts {dict(sorted(Counter(sizes).items()))}, "
          f"{sum(payloads):,} payloads, {sum(byte_counts)/2**30:.3f} GiB, "
          f"FNV {'skipped' if args.quick else 'verified'}")


if __name__ == "__main__":
    main()
