"""Read-only checks for the seven whole-plant bakes and both island manifests."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct

import numpy as np

if __package__:
    from .cut_coarse import POPCOUNT, check_tree, fingerprint
else:
    from cut_coarse import POPCOUNT, check_tree, fingerprint


BASE = Path(__file__).resolve().parents[2] / "resource/comparison_bakes/Moana"
PBRT = Path(os.getenv("MOANA_GRIDS", Path.home() / "MoanaVoxelBakes")) / "island/island/pbrt-v4"
# (finest grid side, whole plants in the original PBRT entry)
PLANTS = {
    "isHibiscus": (256, 5),
    "isHibiscusYoung": (128, 6),
    "isPandanusA": (256, 8),
    "isGardeniaA": (128, 14),
    "isBayCedarA1": (128, 9),
    "isIronwoodA1": (512, 2),
    "isKava": (64, 3),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def placements(assets, name):
    source = (assets / name / (name + ".pbrt")).read_text(encoding="utf-8-sig")
    source = re.sub(r"#[^\n]*", "", source)
    matrices = []
    for match in re.finditer(r'\bTransform\s*\[([^\]]+)\]\s*ObjectInstance\s+"([^"]+)"', source):
        values = tuple(map(float, match[1].split()))
        require(match[2] == name and len(values) == 16 and values[3::4] == (0, 0, 0, 1),
                f"Unexpected PBRT placement for {name}")
        require(np.isfinite(values).all() and abs(np.linalg.det(np.reshape(values, (4, 4)))) > 1e-9,
                f"Invalid PBRT transform for {name}")
        matrices.append(values)
    require(len(matrices) == source.count("ObjectInstance") == PLANTS[name][1], f"PBRT count for {name}")
    return matrices


def read_scene(path):
    scene = json.loads(path.read_text(encoding="utf-8-sig"))
    prototypes = scene.pop("prototypes")
    instances = scene.pop("instances")
    paths = []
    for proto in prototypes:
        grid = (path.parent / proto["file"]).resolve(strict=True)
        paths.append((grid, proto.get("maxLODLevel")))
    # Compare by resource and draw settings so a harmless prototype reorder is allowed.
    draws = Counter()
    for inst in instances:
        i = inst["prototype"]
        require(type(i) is int and 0 <= i < len(paths), f"Bad instance index in {path}")
        draws[(*paths[i], tuple(inst.get("transform", ())))] += 1
    return scene, Counter(paths), draws


def check_manifest(filename, folder, matrices):
    original, old, draws = read_scene(BASE / "isDunesA-split" / filename)
    scene, current, actual = read_scene(folder / filename)
    require(original == scene, f"{filename}: non-voxel data changed")
    require(old.total() == 46 and draws.total() == 3164, f"{filename}: unexpected baseline")
    paths = {}
    for name, transforms in matrices.items():
        prior, = [p for p in old if p[0].stem == name]
        require(prior[1] is None and old[prior] == draws[(*prior, ())] == 1, f"Old {name} placement")
        del old[prior]
        del draws[(*prior, ())]
        grid = (folder / "grids" / (name + ".bin")).resolve()
        if name == "isBayCedarA1" and (grid, None) not in current:
            grid = (BASE / "isDunesB-instances/grids/isBayCedarA1-DunesB.bin").resolve(strict=True)
        require(grid != prior[0] and (prior not in current), f"Old mixed grid retained for {name}")
        paths[name] = grid
        # New plants use automatic LOD even when DunesB is locked to LOD0.
        key = (grid, None)
        if key not in old or current[key] > old[key]:
            old[key] += 1
        draws.update((*key, matrix) for matrix in transforms)
    require(current == old, f"{filename}: incorrect prototypes, paths or LOD settings")
    require(actual == draws, f"{filename}: missing or misplaced instances {list((draws-actual).items())[:1]}")
    print(f"{filename}: {current.total()} prototypes, {actual.total()} placements, "
          f"{sum(map(len, matrices.values()))} PBRT matrices matched")
    return paths


def check_exports(folder, matrices, paths):
    if (folder / "instances.json").exists():
        other, prototypes, draws = read_scene(folder / "instances.json")
        expected = Counter((paths[name], None, xf) for name in matrices for xf in matrices[name])
        require(not other and prototypes == Counter((p, None) for p in paths.values()) and draws == expected,
                "Standalone plant manifest differs from full scene")
    if (folder / "bake-summary.json").exists():
        summary = json.loads((folder / "bake-summary.json").read_text(encoding="utf-8-sig"))
        require(Counter(r["name"] for r in summary["prototypes"]) == Counter(paths.keys()),
                "Missing or duplicate plant summaries")
        for row in summary["prototypes"]:
            path = paths[row["name"]]
            require(row["placements"] == len(matrices[row["name"]]) and
                    (folder / row["file"]).resolve() == path, f"{path}: wrong plant summary")
            for ext in ("", ".meta", ".vmat", ".vbm"):
                with Path(str(path) + ext).open("rb") as f:
                    require(hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"][ext],
                            f"{path}{ext}: SHA256 mismatch")


def allowed_bits():
    # VBM1 partitions the 32 samples evenly among the compacted lobes.
    table = np.zeros((9, 256), dtype="<u4")
    for count in range(1, 9):
        for valid in range(1 << count):
            table[count, valid] = sum((1 << (32 * (j + 1) // count)) - (1 << (32 * j // count))
                                      for j in range(count) if valid & (1 << j))
    return table


ALLOWED = allowed_bits()


def chunks(n, size=65536):
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def verify_grid(path, side, fnv=False):
    depth = side.bit_length() - 1
    meta, mat, mask = (Path(str(path) + ext) for ext in (".meta", ".vmat", ".vbm"))
    with path.open("rb") as f:
        h = struct.unpack("<6f3I4xQ3I", f.read(60))
        require(h[-1] == depth and h[6:9] == (side,) * 3 and np.isfinite(h[:6]).all()
                and h[3] > 0 and h[3:6] == (h[3],) * 3, f"{path}: invalid grid layout")
        counts = struct.unpack(f"<{depth + 1}I", f.read(4 * (depth + 1)))
        n = h[9]
        size = path.stat().st_size
        require(min(counts) and n == sum(counts[-4:]) and size == f.tell() + sum(counts)*12 + n*176,
                f"{path}: bad octree size or LOD counts")
        nodes = np.fromfile(f, "<u4", sum(counts) * 3).reshape(-1, 3)
        check_tree(nodes, counts, depth - 3)
        for s in chunks(n):
            require(np.isfinite(np.fromfile(f, "<f4", (s.stop - s.start)*44)).all(), f"{path}: geometry")
    props = dict(line.split("=", 1) for line in meta.read_text().splitlines() if line)
    target = dict(format="FalcorVoxelization", version=4, maxDepth=depth, generatedLodLevels=3,
                  projectionEncoding="octahedral", projectionResolution=4, totalNodes=sum(counts), binarySize=size)
    require(all(props.get(k) == str(v) for k, v in target.items()), f"{path}: metadata mismatch")

    with mat.open("rb") as f:
        m = struct.unpack("<8I4Q4I", f.read(80))
    with mask.open("rb") as f:
        b = struct.unpack("<8I2Q", f.read(48))
    require(m[:9] == (0x32544D56, 2, 80, 12, n, 8, depth, 3, size) and not any(m[12:]),
            f"{path}: invalid VMT2 header")
    require(b == (0x314D4256, 1, 48, 68, 4, 32, n, 0, size, m[9]) and
            m[10] == mask.stat().st_size == 48 + n*68, f"{path}: stale or truncated VBM1")
    if fnv:
        require(fingerprint(path) == m[8:10] and fingerprint(mask) == m[10:12], f"{path}: FNV mismatch")

    records = np.memmap(mat, mode="r", dtype="<u4", offset=80, shape=(n, 3))
    masks = np.memmap(mask, mode="r", dtype="<u4", offset=48, shape=(n, 17))
    pool = 0
    for s in chunks(n):
        first, source, area = records[s].T
        area = area.view("<f4")
        require((source <= 255).all() and np.isfinite(area).all() and (area >= 0).all(),
                f"{path}: invalid area or source lobe mask")
        num = POPCOUNT[source]
        ends = pool + np.cumsum(num)
        require(np.array_equal(first, ends - num), f"{path}: lobe directory out of sequence")
        pool = int(ends[-1])
        bits = masks[s]
        valid = bits[:, 16] >> 8
        require(np.array_equal(bits[:, 16] & 255, source) and not (valid >> num).any(),
                f"{path}: invalid VBM1 metadata")
        require(not (np.bitwise_or.reduce(bits[:, :16], axis=1) & ~ALLOWED[num, valid]).any(),
                f"{path}: visibility bits assigned to absent lobes")
    require(pool and mat.stat().st_size == 80 + 12*n + 44*pool, f"{path}: material pool size")
    lobes = np.memmap(mat, mode="r", dtype="<f4", offset=80 + 12*n, shape=(pool, 11))
    for s in chunks(pool):
        values = lobes[s]
        require(np.isfinite(values).all() and (values[:, 0] > 0).all()
                and ((values[:, 4] >= 0) & (values[:, 4] <= 1)).all()
                and (abs((values[:, 1:4] ** 2).sum(axis=1) - 1) <= .01).all(), f"{path}: material lobes")
    print(f"{path.name}: {side}^3, LODs {counts[-4:][::-1]}, {pool:,} active lobes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", PBRT))
    parser.add_argument("--folder", type=Path, default=BASE / "plant-instances")
    parser.add_argument("--fnv", action="store_true", help="Also recompute FNV-1a on geometry and masks")
    args = parser.parse_args()
    matrices = {name: placements(args.assets, name) for name in PLANTS}
    paths = check_manifest("scene-m1.json", args.folder, matrices)
    require(paths == check_manifest("scene-m1-lod0.json", args.folder, matrices), "LOD presets disagree")
    check_exports(args.folder, matrices, paths)
    for name, path in paths.items():
        verify_grid(path, PLANTS[name][0], args.fnv)


if __name__ == "__main__":
    main()
