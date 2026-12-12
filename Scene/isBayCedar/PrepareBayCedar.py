"""Convert the supplied isBayCedarA1 VKS into material-separated, indexed PLY chunks."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
PARTS = ("bark", "leaves")


def load_model(path):
    with path.open("rb") as stream:
        magic, version, count, num_tris, *transform = struct.unpack("<IIQQ6f", stream.read(48))
        if (magic, version, count) != (0xABCABC, 1, 2):
            raise ValueError("Expected the two-material Bay Cedar VKS v1 file")
        for name in PARTS:
            n, = struct.unpack("<Q", stream.read(8))
            if n != len(name) or stream.read(n+1) != name.encode() + b"\0":
                raise ValueError("Unexpected material table")
        start = stream.tell()
        stream.seek(start + 49*num_tris)
        if stream.read(5) != bytes.fromhex("0ffee000"):
            raise ValueError("Unexpected VKS layout or incomplete data")
    # Positions and octahedral normals are in two separate per-corner arrays.
    pos = np.memmap(path, dtype="<u8", mode="r", offset=start, shape=(num_tris,3))
    attr = np.memmap(path, dtype="<u8", mode="r", offset=start+24*num_tris, shape=pos.shape)
    ids = np.memmap(path, dtype="u1", mode="r", offset=start+48*num_tris, shape=(num_tris,))
    return pos, attr, ids, np.array(transform, dtype=np.float32)


def unpack(pos, attr, xf):
    xyz = np.stack([(pos >> bit) & 0x1fffff for bit in (0, 21, 42)], axis=1).astype(np.float32)
    xyz = xyz * xf[:3] + xf[3:]
    x = (attr & 65535).astype(np.float32) / 32767.5 - 1
    y = (attr >> 16).astype(np.float32) / 32767.5 - 1
    z = 1 - abs(x) - abs(y)
    t = np.maximum(-z, 0)
    normal = np.column_stack((x + np.where(x >= 0, -t, t), y + np.where(y >= 0, -t, t), z))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # Match the Y-up OBJ coordinate frame, preserving triangle winding.
    xyz[:, 0] *= -1
    normal[:, 0] *= -1
    return np.ascontiguousarray(np.column_stack((xyz[:, [0,2,1]], normal[:, [0,2,1]])), dtype="<f4")


def write_chunk(path, pos, attr, xf):
    # Compare packed bytes exactly. Preserve normal discontinuities across creases.
    packed = np.empty(pos.size, dtype=[("p","<u8"),("n","<u4")])
    packed["p"] = pos.ravel()
    packed["n"] = attr.ravel()
    unique, indices = np.unique(packed.view("V12"), return_inverse=True)
    unique = unique.view(packed.dtype)
    vertices = unpack(unique["p"], unique["n"], xf)
    indices = indices.reshape(-1,3)
    if not np.array_equal(unique["p"][indices], pos) or not np.array_equal(unique["n"][indices], attr):
        raise ValueError("Index reconstruction failed")
    faces = np.empty(len(indices), dtype=[("size","u1"),("indices","<u4",3)])
    faces["size"] = 3
    faces["indices"] = indices
    with path.open("wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(vertices)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property float nx\nproperty float ny\nproperty float nz\n"
                 f"element face {len(faces)}\nproperty list uchar uint vertex_indices\nend_header\n").encode())
        vertices.tofile(f)
        faces.tofile(f)
    return vertices[:,:3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="isBayCedarA1.vks from the model directory")
    args = parser.parse_args()
    pos, attr, ids, xf = load_model(args.source)
    out = HERE / "geometry"
    out.mkdir(exist_ok=True)
    bounds_min, bounds_max = np.full(3, np.inf), np.full(3, -np.inf)
    summary = {"source": args.source.name, "triangles": len(ids), "parts": {}}
    if ids.max() > 1:
        raise ValueError("Invalid material ID")
    for mid, name in enumerate(PARTS):
        tri = np.flatnonzero(ids == mid)
        vertices = 0
        chunks = 0
        for start in range(0, len(tri), 90000):
            pick = tri[start:start+90000]
            attributes = attr[pick]
            if np.any(attributes >> 32):
                raise ValueError("Expected constant UVs in the supplied VKS")
            points = write_chunk(out / f"{name}-{chunks:03d}.ply", pos[pick], attributes, xf)
            bounds_min = np.minimum(bounds_min, points.min(axis=0))
            bounds_max = np.maximum(bounds_max, points.max(axis=0))
            vertices += len(points)
            chunks += 1
            if chunks % 20 == 0:
                print(name, start + len(pick), "triangles", flush=True)
        summary["parts"][name] = dict(chunks=chunks, vertices=vertices, triangles=len(tri))
    summary["bounds"] = [bounds_min.tolist(), bounds_max.tolist()]
    text = json.dumps(summary, indent=2, allow_nan=False)
    print(text)
    (out/"model.json").write_text(text+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
