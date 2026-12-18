"""Merge the six PBRT isMountainB terrain meshes for Falcor's opaque ground pass."""
import argparse
import os
from pathlib import Path
import re

from merge_dunes_terrain import FACE, HEADER, VERTEX, read_surface


# The current PBRT reader and M1 reference replace the mountain Ptex textures
# with linear gray and zero displacement. The PLY coordinates are world-space.
MOUNTAIN_ALBEDO = (0.5, 0.5, 0.5)
FACE_COUNTS = (62904, 19542, 19506, 19478, 16190, 6400)


def active(path):
    text = path.read_text(encoding="utf-8-sig")
    return " ".join(re.sub(r"#[^\n]*", "", text).split())


def terrain_files(folder):
    scene = active(folder / "isMountainB.pbrt")
    placement = 'Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ] ObjectInstance "isMountainB"'
    if placement not in scene or scene.count('ObjectInstance "isMountainB"') != 1:
        raise ValueError("Expected a single isMountainB placement at identity")
    objects = active(folder / "objects.pbrt")
    definition = 'ObjectBegin "isMountainB" Include "isMountainB/isMountainB_geometry.pbrt" ObjectEnd'
    if definition not in objects or objects.count('ObjectBegin "isMountainB"') != 1:
        raise ValueError("Unexpected isMountainB terrain definition")
    geometry = active(folder / "isMountainB_geometry.pbrt")
    # A changed texture type, an extra transform, or a different material
    # requires revisiting the per-surface fallback before exporting.
    pattern = re.compile(
        r'AttributeBegin Texture "([^"]+)" "spectrum" "ptex" "string filename" \[ "[^"]+\.ptx" \] '
        r'Texture "([^"]+)" "float" "ptex" "string filename" \[ "[^"]+\.ptx" \] '
        r'Material "diffuse" "texture reflectance" "\1" "texture displacement" "\2" '
        r'Shape "plymesh" "string filename" "isMountainB/([^"]+)" AttributeEnd'
    )
    matches = list(pattern.finditer(geometry))
    names = [f"isMountainB_geometry_{i:05d}.ply" for i in range(1, len(FACE_COUNTS) + 1)]
    if [m[3] for m in matches] != names or " ".join(m[0] for m in matches) != geometry:
        raise ValueError("Expected the six untransformed isMountainB diffuse Ptex surfaces")
    return [folder / name for name in names]


def merge_terrain(assets, output):
    """Keep all vertex attributes, triangle winding and source face IDs."""
    vertices, faces = bytearray(), bytearray()
    for path, count in zip(terrain_files(Path(assets) / "isMountainB"), FACE_COUNTS):
        nv, points, triangles = read_surface(path)
        if len(triangles) != count * FACE.size:
            raise ValueError(f"Unexpected face count in {path}")
        base = len(vertices) // VERTEX.size
        vertices.extend(points)
        for size, a, b, c, face_id in FACE.iter_unpack(triangles):
            if size != 3 or min(a, b, c) < 0 or max(a, b, c) >= nv:
                raise ValueError(f"Invalid triangle in {path}")
            faces.extend(FACE.pack(3, base + a, base + b, base + c, face_id))

    data = HEADER % (len(vertices) // VERTEX.size, len(faces) // FACE.size) + vertices + faces
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        with output.open("xb") as stream:
            stream.write(data)
    if output.read_bytes() != data:
        raise ValueError(f"Refusing to replace different terrain data in {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(merge_terrain(args.assets, args.output))
