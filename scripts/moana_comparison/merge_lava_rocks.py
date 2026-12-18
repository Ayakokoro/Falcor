"""Export both isLavaRocks placements as one world-space opaque Falcor PLY."""
import argparse
import math
import os
from pathlib import Path
import re

if __package__:
    from .merge_dunes_terrain import FACE, HEADER, VERTEX, read_surface
else:
    from merge_dunes_terrain import FACE, HEADER, VERTEX, read_surface


# Match the PBRT comparison loader's constant diffuse fallback for Ptex.
LAVA_ALBEDO = (0.5, 0.5, 0.5)
OBJECTS = {"isLavaRocks": 2, "isLavaRocks1": 10}


def active(path):
    return " ".join(re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8-sig")).split())


def rock_surfaces(folder):
    scene = active(folder / "isLavaRocks.pbrt")
    placements = list(re.finditer(
        r'AttributeBegin Transform \[ ([^]]+) \] ObjectInstance "([^"]+)" AttributeEnd', scene))
    expected = ('AttributeBegin Include "isLavaRocks/objects.pbrt" '
                + " ".join(m[0] for m in placements) + " AttributeEnd")
    if [m[2] for m in placements] != list(OBJECTS) or scene != expected:
        raise ValueError("Expected the two original isLavaRocks placements")
    library = " ".join(
        f'AttributeBegin ObjectBegin "{name}" Include "isLavaRocks/{name}_geometry.pbrt" ObjectEnd AttributeEnd'
        for name in OBJECTS)
    if active(folder / "objects.pbrt") != library:
        raise ValueError("Unexpected isLavaRocks object library")

    surface = re.compile(
        r'AttributeBegin Texture "([^"]+)" "spectrum" "ptex" "string filename" \[ "[^"]+\.ptx" \] '
        r'Texture "([^"]+)" "float" "ptex" "string filename" \[ "[^"]+\.ptx" \] '
        r'Material "coateddiffuse" "float roughness" [.\d]+ "texture reflectance" "\1" "texture displacement" "\2" '
        r'Shape "plymesh" "string filename" "isLavaRocks/([^"]+)" AttributeEnd')
    for placement in placements:
        matrix = list(map(float, placement[1].split()))
        if len(matrix) != 16 or not all(map(math.isfinite, matrix)) or matrix[3::4] != [0, 0, 0, 1]:
            raise ValueError("Invalid affine rock transform")
        name = placement[2]
        geo = active(folder / f"{name}_geometry.pbrt")
        meshes = list(surface.finditer(geo))
        files = [f"{name}_geometry_{i:05d}.ply" for i in range(1, OBJECTS[name] + 1)]
        if [m[3] for m in meshes] != files or " ".join(m[0] for m in meshes) != geo:
            raise ValueError(f"Unexpected geometry or additional transform in {name}")
        for filename in files:
            yield folder / filename, matrix


def world_vertices(vertices, matrix):
    # PBRT stores the three basis vectors and translation in consecutive columns.
    a, d, g, _, b, e, h, _, c, f, i, _, tx, ty, tz, _ = matrix
    # The cofactor matrix equals the inverse transpose times the determinant.
    # Both placements preserve winding and the normal is normalized below.
    A, B, C = e*i - f*h, f*g - d*i, d*h - e*g
    D, E, F = c*h - b*i, a*i - c*g, b*g - a*h
    G, H, I = b*f - c*e, c*d - a*f, a*e - b*d
    if a*A + b*B + c*C <= 0:
        raise ValueError("Expected a nonsingular orientation-preserving rock transform")
    for x, y, z, nx, ny, nz, u, v in VERTEX.iter_unpack(vertices):
        sx, sy, sz = A*nx+B*ny+C*nz, D*nx+E*ny+F*nz, G*nx+H*ny+I*nz
        length = math.sqrt(sx*sx + sy*sy + sz*sz)
        yield VERTEX.pack(a*x+b*y+c*z+tx, d*x+e*y+f*z+ty, g*x+h*y+i*z+tz,
                          sx/length, sy/length, sz/length, u, v)


def lava_rocks_bytes(assets):
    """Keep source face IDs, UVs and winding while applying both instance transforms."""
    vertices, faces = bytearray(), bytearray()
    for path, matrix in rock_surfaces(Path(assets) / "isLavaRocks"):
        nv, points, triangles = read_surface(path)
        base = len(vertices) // VERTEX.size
        vertices.extend(b"".join(world_vertices(points, matrix)))
        for count, a, b, c, face_id in FACE.iter_unpack(triangles):
            if count != 3 or min(a, b, c) < 0 or max(a, b, c) >= nv:
                raise ValueError(f"Invalid triangle in {path}")
            faces.extend(FACE.pack(3, base + a, base + b, base + c, face_id))
    counts = len(vertices) // VERTEX.size, len(faces) // FACE.size
    if counts != (197540, 98770):
        raise ValueError(f"Unexpected isLavaRocks vertex and face counts {counts}")
    return HEADER % counts + vertices + faces


def merge_lava_rocks(assets, output):
    data = lava_rocks_bytes(assets)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        with output.open("xb") as stream:
            stream.write(data)
    if output.read_bytes() != data:
        raise ValueError(f"Refusing to replace different rock data in {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(merge_lava_rocks(args.assets, args.output))
