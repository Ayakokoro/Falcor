"""Estimate sparse world blocks from the existing Moana grids, without baking.

Counts include every block overlapped by an occupied *old* leaf. They are
estimates for planning only. Use the original geometry to bin actual bake jobs.
Water and coastal sand stay in the triangle pass at every scale.
"""
import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import struct

import numpy as np

from bake_coast_vegetation import NAME, check, layout, vegetation_source


ROOT = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
ORIGIN = np.array([-40960, -40960, -73728])
BITS = np.arange(3, dtype=np.int32)
MASKS = 1 << np.arange(8, dtype=np.uint32)


def hybrid_inputs(root):
    """Apply the same sand/vegetation split as the M1 and Frame 90 hybrids."""
    scene = json.loads((root / "hybrid/scene-hybrid.json").read_text(encoding="utf-8-sig"))
    paths = [Path(p["file"]) for p in scene["prototypes"]]
    if scene["instances"] != [dict(prototype=i) for i in range(len(paths))]:
        raise ValueError("Expected the original hybrid scene with identity placements")
    ocean = scene["ocean"]
    assets = Path(ocean["directory"]).parent
    for i in (1, 2):
        (Path(ocean["directory"]) / f"osOcean_geometry_{i:05d}.ply").resolve(strict=True)
    sand = assets / "isCoastline/isCoastline_geometry_00001.ply"
    if sand.read_bytes() != sand.with_name("isCoastline_geometry_00002.ply").read_bytes():
        raise ValueError("Coast PLYs differ. Check triangle coverage before excluding the ground")
    coast = dict(file=sand.as_posix(), albedo=[0.59, 0.59, 0.61])
    names = [p.stem for p in paths]
    if len(names) != len(set(names)) or "osOcean" in names or NAME in names:
        raise ValueError("Unexpected or duplicate components in the original hybrid scene")
    index = names.index("isCoastline")
    vegetation = root / "grids" / NAME / (NAME + ".bin")
    check(vegetation, paths[index])
    if (vegetation.parent / "source.pbrt").read_text(encoding="utf-8-sig") != vegetation_source(assets):
        raise ValueError("The vegetation source must exclude the coastal sand instance")
    paths[index] = vegetation
    return paths, dict(ocean=ocean, coast=coast)


def estimate(path, edge):
    """Stop descending when an occupied node lies entirely inside one block."""
    with path.open("rb") as f:
        header = f.read(60)
        depth = struct.unpack_from("<I", header, 56)[0]
        counts = struct.unpack(f"<{depth+1}I", f.read(4*(depth+1)))
        tree = np.memmap(f, mode="r", dtype="<u4", offset=f.tell(), shape=(sum(counts), 3))
    x, y, z, step = struct.unpack_from("<4f", header)
    relative = np.array([x, y, z]) - ORIGIN
    xyz = np.zeros((1, 3), dtype=np.int32)
    indices = np.array([0])
    blocks = set()
    for level in range(depth + 1):
        width = step * (1 << (depth - level))
        lo = np.floor((relative + xyz * width) / edge).astype(np.int32)
        hi = np.ceil((relative + (xyz + 1) * width) / edge).astype(np.int32) - 1
        split = np.any(lo != hi, axis=1)
        blocks.update(map(tuple, np.unique(lo[~split], axis=0).tolist()))
        if not split.any():
            break
        if level == depth:
            boxes = np.column_stack((lo[split], hi[split]))
            for box in np.unique(boxes, axis=0).tolist():
                blocks.update(product(*(range(box[i], box[i+3]+1) for i in range(3))))
            break
        first, mask = tree[indices[split], :2].T
        # Child indices are absolute, in increasing octant order per parent.
        parent, octant = np.nonzero(mask[:, None] & MASKS)
        sizes = np.bincount(parent)
        starts = np.cumsum(sizes) - sizes
        indices = first[parent] + np.arange(len(parent)) - starts[parent]
        xyz = 2 * xyz[split][parent] + ((octant.astype(np.int32)[:, None] >> BITS) & 1)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pitch", type=float, required=True, help="Finest voxel edge in world units")
    parser.add_argument("--block-size", type=int, default=256, help="Voxels along a block edge")
    parser.add_argument("--levels", type=int, default=4, help="Total number of scales to estimate")
    parser.add_argument("--block-lods", action="store_true",
                        help="Keep each block's footprint fixed and generate LODs inside it, as in --grid-block -l")
    parser.add_argument("--output", type=Path, help="Save a planning report with separate PBRT and triangle inputs")
    args = parser.parse_args()
    pitch, size = float(np.float32(args.pitch)), args.block_size
    if not math.isfinite(pitch) or pitch <= 0 or size < 1 or size & (size - 1) or args.levels < 1:
        parser.error("Use a positive pitch and level count, and a power-of-two block size")
    paths, triangles = hybrid_inputs(ROOT)
    extent = 0
    for path in paths:
        x, y, z, step, nx, ny, nz = layout(path)
        low = np.array([x, y, z]) - ORIGIN
        if np.any(low < 0):
            raise ValueError(f"{path} extends below the Moana grid origin")
        extent = max(extent, max(low + step * np.array([nx, ny, nz])))
    count = max(size, 1 << max(0, math.ceil(math.log2(extent / pitch))))
    level_limit = size if args.block_lods else count // size
    if count > 1 << 19 or args.levels > level_limit.bit_length():
        parser.error("Layout exceeds 19-bit coordinates or requests too many levels for this block layout")
    blocks = set()
    candidates = {}
    for path in paths:
        hits = estimate(path, size * pitch)
        blocks.update(hits)
        if args.block_lods and args.output:
            for xyz in hits:
                candidates.setdefault(xyz, []).append(path.stem)
    sources = [(p.parent / "source.pbrt").resolve(strict=True).as_posix() for p in paths]
    report = dict(origin=ORIGIN.tolist(), resolution=count, finestPitch=pitch, blockSize=size,
                  voxelSources=sources, trianglePass=triangles, estimates=[])
    print("Triangle pass only: osOcean and isCoastline sand. Coast vegetation stays voxelized.")
    print(f"Estimated from {len(paths)} voxel grids. Overlap counts only, not bake jobs.")
    print("--grid-layout", *ORIGIN, pitch, count, count, count)
    if args.block_lods:
        report.update(lodLayout="withinBlock", divisions=count // size, additionalLods=args.levels - 1,
                      blockWorldWidth=size * pitch,
                      candidateBlocks=[dict(xyz=xyz, candidateSources=candidates[xyz]) for xyz in sorted(candidates)])
        print(f"--grid-block {count // size} X Y Z -l {args.levels - 1}   (one output per nonempty block)")
    print("LOD    pitch   cells_per_edge  block_width  blocks_per_axis  candidate_blocks")
    for level in range(args.levels):
        spacing = pitch * (1 << level)
        cells = size >> level if args.block_lods else size
        divisions = count // size if args.block_lods else (count // size) >> level
        row = dict(level=level, pitch=spacing, candidateBlocks=len(blocks))
        if args.block_lods:
            row["cellsPerEdge"] = cells
        report["estimates"].append(row)
        print(f"{level:3} {spacing:9.5f} {cells:15} {cells*spacing:12g} {divisions:16} {len(blocks):17}")
        if not args.block_lods:
            blocks = {(x//2, y//2, z//2) for x, y, z in blocks}
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
