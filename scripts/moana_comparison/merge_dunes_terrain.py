"""Combine the two isDunesB soil surfaces in Falcor's opaque coast PLY layout."""
import argparse
import math
import os
from pathlib import Path
import re
import struct


SOIL_ALBEDO = (0.49, 0.43, 0.39)  # materials.pbrt, soilSimple, linear diffuse
SURFACES = ("isDunesB_geometry_00001.ply", "isDunesB_geometry_00002.ply")
VERTEX = struct.Struct("<8f")
FACE = struct.Struct("<B4i")
HEADER = b"""ply
format binary_little_endian 1.0
element vertex %d
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float u
property float v
element face %d
property list uint8 int vertex_indices
property int face_indices
end_header
"""


def read_surface(path):
    data = path.read_bytes()
    header, end, body = data.partition(b"end_header\n")
    counts = re.findall(rb"(?m)^element (?:vertex|face) ([0-9]+)$", header)
    if len(counts) != 2 or not end:
        raise ValueError(f"Missing PLY header or counts in {path}")
    nv, nf = map(int, counts)
    if not nv or not nf or header + end != HEADER % (nv, nf):
        raise ValueError(f"Unexpected Moana soil PLY format in {path}")
    if len(body) != nv * VERTEX.size + nf * FACE.size:
        raise ValueError(f"Incorrect PLY size in {path}")
    vertices = body[:nv * VERTEX.size]
    for v in VERTEX.iter_unpack(vertices):
        if not all(map(math.isfinite, v)) or not any(v[3:6]):
            raise ValueError(f"Invalid vertex or normal in {path}")
    return nv, vertices, body[nv * VERTEX.size:]


def merge_terrain(assets, output):
    """Preserve the original vertex bytes, winding and per-source face IDs."""
    folder = Path(assets) / "isDunesB"
    # The PBRT source places both soil meshes once at identity. Their vertices
    # are already in the same world space as the XGen placements.
    scene = (folder / "isDunesB.pbrt").read_text(encoding="utf-8-sig")
    placement = 'Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ] ObjectInstance "isDunesB"'
    if placement not in " ".join(scene.split()) or scene.count('ObjectInstance "isDunesB"') != 1:
        raise ValueError("Expected one identity placement of the isDunesB terrain")
    geo = (folder / "isDunesB_geometry.pbrt").read_text(encoding="utf-8-sig")
    active = " ".join(re.sub(r"#[^\n]*", "", geo).split())
    expected = " ".join(
        f'AttributeBegin NamedMaterial "soilSimple" Shape "plymesh" "string filename" "isDunesB/{name}" AttributeEnd'
        for name in SURFACES
    )
    if active != expected:
        raise ValueError("Expected two untransformed soilSimple surfaces in isDunesB")

    vertices, faces = bytearray(), bytearray()
    for name in SURFACES:
        nv, points, triangles = read_surface(folder / name)
        base = len(vertices) // VERTEX.size
        vertices.extend(points)
        for count, i, j, k, face_id in FACE.iter_unpack(triangles):
            if count != 3 or min(i, j, k) < 0 or max(i, j, k) >= nv:
                raise ValueError(f"Invalid triangle in {name}")
            faces.extend(FACE.pack(3, base + i, base + j, base + k, face_id))
    data = HEADER % (len(vertices) // VERTEX.size, len(faces) // FACE.size) + vertices + faces
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        with output.open("xb") as f:
            f.write(data)
    if output.read_bytes() != data:
        raise ValueError(f"Contents differ from merged dunes, refusing to replace {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(merge_terrain(args.assets, args.output))
