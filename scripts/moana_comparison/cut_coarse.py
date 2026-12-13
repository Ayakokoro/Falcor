"""Cut aligned boxes from a v4 voxel grid with a mask-free VMT2 companion.

Coordinates are half-open leaf-cell indices in the input grid. The output
directory must be new. The retained geometry and shading records are copied
verbatim. The two source polygon statistics are unavailable after a cut.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import struct

import numpy as np


DEFAULT_MIN = (256, 320, 896)
DEFAULT_MAX = (384, 384, 960)
VMT = struct.Struct("<8I4Q4I")
NO_DATA = 0xFFFFFFFF
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def fingerprint(path):
    """VisibilityMaskFile::Fingerprint, including all header padding bytes."""
    value = 14695981039346656037
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            for byte in chunk:
                value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return f.tell(), value


def hash_workers():
    # Some restricted Windows sessions do not support multiprocessing pipes.
    try:
        return ProcessPoolExecutor(max_workers=2)
    except OSError:
        return ThreadPoolExecutor(max_workers=1)


def level_offsets(counts):
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=offsets[1:])
    return offsets


def check_tree(nodes, counts, first):
    offsets = level_offsets(counts)
    start = offsets[first]
    if (counts[0] != int(bool(len(nodes))) or offsets[-1] != len(nodes)
            or np.any(nodes[:start, 2] != NO_DATA)
            or not np.array_equal(nodes[start:, 2], np.arange(len(nodes)-start, dtype="<u4"))):
        raise ValueError("Invalid v4 breadth-first payload indices")
    for level, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        bases, masks = nodes[lo:hi, :2].T
        if level == len(counts) - 1:
            if np.any(masks):
                raise ValueError("Leaf with children")
            continue
        if np.any(masks == 0) or np.any(masks > 255):
            raise ValueError("Invalid internal child mask")
        ends = hi + level_offsets(POPCOUNT[masks])
        if ends[-1] != offsets[level+2] or not np.array_equal(bases, ends[:-1]):
            raise ValueError("Invalid breadth-first child links")


def checked_boxes(shape, edge, low, high, additional_boxes):
    boxes = ((low, high), *additional_boxes)
    for lower, upper in boxes:
        if len(lower) != 3 or len(upper) != 3 or any(
                not (0 <= lo < hi <= n) or lo % edge or hi % edge for lo, hi, n in zip(lower, upper, shape)):
            raise ValueError(f"Box must be inside {shape} and aligned to {edge} leaf cells")
    return boxes


def prune(nodes, counts, first, low, high, *, additional_boxes=()):
    """Remove whole subtrees at the coarsest stored level and prune empty ancestors."""
    side = 1 << (len(counts) - 1)
    boxes = checked_boxes((side,) * 3, side >> first, low, high, additional_boxes)
    offsets = level_offsets(counts)
    keep = np.ones(len(nodes), dtype=bool)

    def visit(index, level, origin, width):
        if not any(all(p < hi and p + width > lo for p, lo, hi in zip(origin, lower, upper))
                   for lower, upper in boxes):
            return True
        if level == first:
            keep[index] = False
            return False
        child, mask = map(int, nodes[index, :2])
        half = width // 2
        for octant in range(8):
            bit = 1 << octant
            if mask & bit:
                xyz = tuple(p + half * ((octant >> axis) & 1) for axis, p in enumerate(origin))
                if not visit(child, level + 1, xyz, half):
                    mask &= ~bit
                child += 1
        nodes[index, 1] = mask
        keep[index] = bool(mask)
        return bool(mask)

    visit(0, 0, (0, 0, 0), side)
    # Below the cut level every child inherits its parent's decision.
    for level in range(first, len(counts) - 1):
        lo, hi, end = offsets[level:level+3]
        keep[hi:end] = np.repeat(keep[lo:hi], POPCOUNT[nodes[lo:hi, 1]])
    new_counts = [int(keep[a:b].sum()) for a, b in zip(offsets, offsets[1:])]
    retained = nodes[keep]
    new_offsets = level_offsets(new_counts)
    for level in range(len(counts) - 1):
        lo, hi = new_offsets[level:level+2]
        retained[lo:hi, 0] = hi + level_offsets(POPCOUNT[retained[lo:hi, 1]])[:-1]
    payload_keep = keep[offsets[first]:]
    retained[new_offsets[first]:, 2] = np.arange(payload_keep.sum(), dtype="<u4")
    check_tree(retained, new_counts, first)
    return retained, new_counts, payload_keep


def copy_records(src, dst, keep, stride, repeats=None):
    """Read sequentially, with at most 65536 voxels' worth of temporary records."""
    for begin in range(0, len(keep), 65536):
        part = slice(begin, begin + 65536)
        selected = keep[part] if repeats is None else np.repeat(keep[part], repeats[part])
        block = np.fromfile(src, dtype=f"V{stride}", count=len(selected))
        if len(block) != len(selected):
            raise ValueError("Truncated voxel or lobe pool")
        block[selected].tofile(dst)
    if src.read(1):
        raise ValueError("Unexpected trailing records")


def write_material(src, dst, header, keep):
    records = np.fromfile(src, dtype="<u4", count=3 * len(keep)).reshape(len(keep), 3)
    masks = records[:, 1]
    areas = records[:, 2].view("<f4")
    if np.any(masks > 255) or not np.isfinite(areas).all() or np.any(areas < 0):
        raise ValueError("Invalid VMT2 source mask or area")
    sizes = POPCOUNT[masks]
    offsets = level_offsets(sizes)
    if offsets[-1] > NO_DATA or not np.array_equal(records[:, 0], offsets[:-1]):
        raise ValueError("Invalid VMT2 lobe offsets")
    packed = records[keep]
    packed[:, 0] = level_offsets(sizes[keep])[:-1]
    header[4] = len(packed)
    dst.write(bytes(VMT.size))
    packed.tofile(dst)
    copy_records(src, dst, keep, 44, sizes)


def cut(source, output, low=DEFAULT_MIN, high=DEFAULT_MAX, *, additional_boxes=()):
    """Cut the union of [low, high) and additional (low, high) boxes in one pass."""
    source = Path(source).resolve(strict=True)
    output = Path(output).absolute()
    if source.suffix.lower() != ".bin" or output.suffix.lower() != ".bin":
        raise ValueError("Both paths must name .bin files")
    if output.parent.exists():
        raise FileExistsError(f"Choose a new output directory: {output.parent}")
    meta = dict(line.split("=", 1) for line in source.with_suffix(".bin.meta").read_text().splitlines() if "=" in line)
    if (meta["format"], meta["version"], meta["projectionEncoding"], meta["projectionResolution"]) != (
            "FalcorVoxelization", "4", "octahedral", "4"):
        raise ValueError("Expected an octahedral v4 grid")
    with source.open("rb") as geom, source.with_suffix(".bin.vmat").open("rb") as mat:
        head = bytearray(geom.read(60))
        shape = struct.unpack_from("<3I", head, 24)
        payloads = struct.unpack_from("<Q", head, 40)[0]
        depth = struct.unpack_from("<I", head, 56)[0]
        lods = int(meta["generatedLodLevels"])
        if not 0 <= lods <= depth <= 19 or depth != int(meta["maxDepth"]):
            raise ValueError("Invalid depth or stored LOD count")
        boxes = checked_boxes(shape, 1 << lods, low, high, additional_boxes)
        levels = struct.Struct(f"<{depth + 1}I")
        counts = levels.unpack(geom.read(levels.size))
        first = depth - lods
        size = geom.tell() + 12 * sum(counts) + 176 * payloads
        if (not 0 < sum(counts) <= NO_DATA or sum(counts) != int(meta["totalNodes"])
                or payloads != sum(counts[first:]) or size != int(meta["binarySize"])
                or size != source.stat().st_size):
            raise ValueError("Inconsistent grid metadata or size")
        header = list(VMT.unpack(mat.read(VMT.size)))
        if (header[:8] != [0x32544D56, 2, 80, 12, payloads, 8, depth, lods]
                or header[8] != size or header[10] or header[12] > 1 or any(header[13:])):
            raise ValueError("Expected a matching mask-free VMT2 material")
        nodes = np.fromfile(geom, dtype="<u4", count=3 * sum(counts)).reshape(-1, 3)
        check_tree(nodes, counts, first)
        new_nodes, new_counts, keep = prune(nodes, counts, first, low, high, additional_boxes=boxes[1:])
        del nodes
        print("Removed per level (root to leaves):", [a-b for a, b in zip(counts, new_counts)], flush=True)
        # The last two fields are informational polygon counts unavailable in the compact bake.
        struct.pack_into("<QII", head, 40, int(keep.sum()), 0, 0)
        output.parent.mkdir(parents=True, exist_ok=False)
        with hash_workers() as workers:
            before = workers.submit(fingerprint, source)
            with output.open("xb") as dst:
                dst.write(head)
                dst.write(levels.pack(*new_counts))
                new_nodes.tofile(dst)
                copy_records(geom, dst, keep, 176)
            after = workers.submit(fingerprint, output)
            with output.with_suffix(".bin.vmat").open("xb") as dst:
                write_material(mat, dst, header, keep)
                print("Checking input and output FNV-1a fingerprints...", flush=True)
                if before.result() != tuple(header[8:10]):
                    raise ValueError("Source material fingerprint does not match the input grid")
                header[8:10] = after.result()
                dst.seek(0)
                dst.write(VMT.pack(*header))
    meta.update(totalNodes=len(new_nodes), binarySize=header[8], producer="cut_coarse.py")
    # Falcor only accepts the grid once the metadata is published.
    with output.with_suffix(".bin.meta").open("x", encoding="ascii") as f:
        for key, value in meta.items():
            f.write(f"{key}={value}\n")
    print(f"Wrote {output} with {len(new_nodes)} nodes and {header[4]} payloads")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min", type=int, nargs=3, default=DEFAULT_MIN, metavar=("X", "Y", "Z"))
    parser.add_argument("--max", type=int, nargs=3, default=DEFAULT_MAX, metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    cut(args.source, args.output, args.min, args.max)
