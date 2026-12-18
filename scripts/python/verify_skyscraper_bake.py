"""Check the four local Mirror Court voxel grids and the separate triangle plaza.

Run python -B scripts/python/verify_skyscraper_bake.py from the checkout.
--quick skips only the two FNV-1a passes per grid.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import struct

import numpy as np

from avenue_inspect import read_header
from bake_avenue import FILES, digest
from export_voxel_instances import read_instances
from inspect_gltf_objects import mesh_bbox_corners
from verify_avenue_bake import LODS, check_sidecars, check_tree, placements, require


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Scene/Skyscraper/skyscraper.glb"
MANIFEST = ROOT / "resource/comparison_bakes/Skyscraper/instanced-512-cubic/instances.json"
SIDE = 512
PLAZA = 4


def plaza_geometry(path, doc, offset, mesh):
    """Compare the underlying attributes even when their GLB IDs were remapped."""
    primitive, = doc["meshes"][mesh]["primitives"]
    require(primitive.get("mode", 4) == 4 and doc["accessors"][primitive["indices"]]["count"] == 6,
            f"{path}: expected two plaza triangles")

    def view(index):
        desc = doc["bufferViews"][index]
        with path.open("rb") as f:
            f.seek(offset + desc.get("byteOffset", 0))
            data = f.read(desc["byteLength"])
        require(len(data) == desc["byteLength"], f"{path}: truncated buffer view")
        return data

    fields = {}
    for name, index in dict(primitive["attributes"], indices=primitive["indices"]).items():
        attr = dict(doc["accessors"][index])
        fields[name] = (view(attr.pop("bufferView")), attr)
    material = doc["materials"][primitive["material"]]
    texture = doc["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    fields["albedo"] = view(doc["images"][texture["source"]]["bufferView"])
    return fields


def check_scene(source, doc, offset, scene, ground):
    require(len(doc["meshes"]) == 5 and doc["meshes"][PLAZA]["name"].startswith("Plaza"),
            "Expected four buildings followed by the plaza")
    original = read_instances(source)
    require(sorted(row["prototype"] for row in original) == list(range(5)), "Unexpected GLB placements")
    buildings = [row for row in original if row["prototype"] != PLAZA]
    require(len(scene["prototypes"]) == 4 and placements(scene["instances"]) == placements(buildings),
            "Building transforms or instance counts differ from the active GLB scene")
    for i, proto in enumerate(scene["prototypes"]):
        require(proto["file"] == f"grids/mesh_{i:03d}.bin" and proto.get("maxLODLevel", LODS - 1) >= LODS - 1,
                f"Wrong grid or suppressed LOD for mesh {i}")

    plaza, start, _ = read_header(ground)
    def camera_and_light(document):
        active = document["scenes"][document.get("scene", 0)]["nodes"]
        nodes = [document["nodes"][i] for i in active]
        camera, = [n for n in nodes if "camera" in n]
        ext = "KHR_lights_punctual"
        light, = [n for n in nodes if ext in n.get("extensions", {})]
        return camera, document["cameras"][camera["camera"]], light, document["extensions"][ext]

    require(camera_and_light(doc) == camera_and_light(plaza),
            "The active GLB camera or directional light changed during export")
    expected = [dict(p, prototype=0) for p in original if p["prototype"] == PLAZA]
    require(len(plaza["meshes"]) == 1 and placements(read_instances(ground)) == placements(expected),
            "ground.glb must contain exactly one plaza placement and no buildings")
    require(plaza_geometry(source, doc, offset, PLAZA) == plaza_geometry(ground, plaza, start, 0),
            "The exported plaza geometry or base texture changed")


def check_grid(job):
    path, corners, record, quick = job
    try:
        files = {ext: Path(str(path) + ext) for ext in FILES}
        size = sum(f.stat().st_size for f in files.values())
        require(size == record["bytes"] and record["sha256"] == {ext: digest(f) for ext, f in files.items()},
                "File size or SHA-256 mismatch")
        with path.open("rb") as f:
            h = struct.unpack("<6f3I4xQ3I", f.read(60))
            origin, pitch, count, depth = np.array(h[:3]), h[3], h[9], h[-1]
            require(h[6:9] == (SIDE,) * 3 and depth == 9 and pitch > 0 and h[3:6] == (pitch,) * 3,
                    "Expected a 512^3 grid with cubic cells")
            lo, hi = corners.min(axis=1), corners.max(axis=1)
            require(np.allclose(origin + SIDE * pitch / 2, (lo + hi) / 2, rtol=0, atol=1e-4)
                    and np.isclose(pitch * SIDE, (hi - lo).max() * 1.02, rtol=1e-6)
                    and (origin <= lo).all() and (origin + SIDE * pitch >= hi).all(),
                    "Grid does not fit the mesh in its original local coordinates")
            counts = struct.unpack(f"<{depth+1}I", f.read(4 * (depth + 1)))
            require(counts[0] == 1 and min(counts) > 0 and sum(counts[-LODS:]) == count
                    and list(counts[-LODS:][::-1]) == record["levels"]
                    and path.stat().st_size == f.tell() + 12 * sum(counts) + count * 176,
                    "Invalid level counts or geometry size")
            nodes = np.fromfile(f, dtype="<u4", count=3 * sum(counts)).reshape(-1, 3)
            check_tree(nodes, counts, count)
            for _ in range(0, count, 65536):
                require(np.isfinite(np.fromfile(f, dtype="<f4", count=65536 * 44)).all(),
                        "Nonfinite voxel geometry")
        meta = dict(line.split("=", 1) for line in files[".meta"].read_text().splitlines() if line)
        fields = dict(format="FalcorVoxelization", version=4, generatedLodLevels=LODS - 1, maxDepth=depth,
                      totalNodes=sum(counts), binarySize=path.stat().st_size, projectionEncoding="octahedral",
                      projectionResolution=4, lodMode="brute-force")
        require(all(meta.get(k) == str(v) for k, v in fields.items()), "Metadata mismatch")
        check_sidecars(path, files[".vmat"], files[".vbm"], depth, count, quick)
        return count, size
    except (OSError, ValueError, IndexError, struct.error) as error:
        raise ValueError(f"{path}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--quick", action="store_true", help="Skip FNV-1a, still check all SHA-256 hashes")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    folder = args.manifest.parent
    doc, offset, _ = read_header(args.source)
    scene = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    check_scene(args.source, doc, offset, scene, folder / "ground.glb")
    report = json.loads((folder / "bake-summary.json").read_text(encoding="utf-8-sig"))
    settings = report["settings"]
    require(settings["source_sha256"] == digest(args.source) and settings["side"] == SIDE
            and settings["lods"] == LODS and settings["visibility"] == "bitmask"
            and settings["projection_samples"] == 1024, "Source or bake settings differ")
    require(report["prototype_count"] == report["instances"] == len(report["meshes"]) == 4
            and report["ground_mesh"] == PLAZA, "Unexpected summary counts")
    jobs = []
    for i, row in enumerate(report["meshes"]):
        mesh = doc["meshes"][i]
        parts = mesh["primitives"]
        spec = row["spec"]
        require(row["file"] == scene["prototypes"][i]["file"] and spec["mesh"] == i
                and spec["name"] == mesh["name"] and spec["side"] == SIDE
                and spec["primitives"] == len(parts)
                and spec["triangles"] * 3 == sum(doc["accessors"][p["indices"]]["count"] for p in parts),
                f"Source mesh {i} and bake summary disagree")
        jobs.append((folder / row["file"], mesh_bbox_corners(doc, i)[:3], row, args.quick))
    if args.jobs == 1:
        stats = list(map(check_grid, jobs))
    else:
        try:
            workers = ProcessPoolExecutor(max_workers=min(4, args.jobs))
        except PermissionError:
            # Some Windows sessions restrict multiprocessing's named pipes.
            workers = ThreadPoolExecutor(max_workers=min(4, args.jobs))
        with workers as pool:
            stats = list(pool.map(check_grid, jobs))
    payloads, sizes = zip(*stats)
    require(sum(sizes) == report["grid_bytes"], "Total grid bytes mismatch")
    for row, (n, size) in zip(report["meshes"], stats):
        print(f"{row['file']}: LODs {row['levels']}, {n:,} payloads, {size / 2**20:.2f} MiB")
    print(f"Skyscraper OK: 4 x 512^3, 4 placements, {LODS} LODs, {sum(payloads):,} payloads, "
          f"{sum(sizes) / 2**20:.2f} MiB, 2 plaza triangles, FNV {'skipped' if args.quick else 'verified'}")


if __name__ == "__main__":
    main()
