"""Generate a closed extruded V-groove mesh and a shared three-patch sRGB atlas."""
from collections import Counter
from pathlib import Path
import struct
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
GROOVES = 50
WIDTH, LENGTH, THICKNESS, DEPTH = 2., 1.2, .24, .02
SWATCHES = [(0, 0, 255), (255, 0, 0), (137, 137, 137)]


def write_png(path, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    height, width, _ = pixels.shape
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def generate():
    vertices, faces, normals = [], [], {}
    edges = Counter()

    def quad(a, b, c, d, patch=2):
        points = np.array([vertices[i] for i in (a, b, c)])
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        key = tuple(np.round(normal / np.linalg.norm(normal), 9))
        ni = normals.setdefault(key, len(normals) + 1)
        for tri in ((0, 1, 2), (0, 2, 3)):
            ids = [(a, b, c, d)[j] for j in tri]
            edges.update(zip(ids, ids[1:] + ids[:1]))
            faces.append("f " + " ".join(f"{i+1}/{4*patch+j+1}/{ni}" for i, j in zip(ids, tri)))

    # Each section has two ridge/valley vertices and two matching bottom vertices.
    for i in range(2 * GROOVES + 1):
        x = WIDTH * (i / (2 * GROOVES) - .5)
        for y in (-DEPTH if i % 2 else 0., -THICKNESS):
            for z in (-LENGTH / 2, LENGTH / 2):
                vertices.append((x, y, z))
    for i in range(2 * GROOVES):
        a = 4 * i
        quad(a, a+1, a+5, a+4, i % 2)  # decreasing y is blue, increasing y is red
        quad(a+2, a+6, a+7, a+3)
        quad(a+2, a, a+4, a+6)
        quad(a+3, a+7, a+5, a+1)
    quad(2, 3, 1, 0)
    end = 8 * GROOVES
    quad(end+2, end, end+1, end+3)
    if any(count != 1 or edges[b, a] != 1 for (a, b), count in edges.items()):
        raise RuntimeError("Mesh is not closed and consistently oriented")

    lines = ["mtllib GroovedPlate.mtl", "o GroovedPlate"]
    lines += [f"v {x:.8g} {y:.8g} {z:.8g}" for x, y, z in vertices]
    # Keep UVs strictly within a constant patch, including on the crease at a color change.
    for patch in range(len(SWATCHES)):
        for u, v in ((-.02, .45), (.02, .45), (.02, .55), (-.02, .55)):
            lines.append(f"vt {(patch+.5)/3+u:.9f} {v}")
    lines += [f"vn {x} {y} {z}" for x, y, z in normals]
    lines += ["s off", "usemtl GroovedPlate", *faces]
    (HERE / "GroovedPlate.obj").write_text("\n".join(lines) + "\n", encoding="ascii")
    row = np.repeat(np.array(SWATCHES, dtype=np.uint8), 16, axis=0)
    write_png(HERE / "Albedo.png", np.tile(row, (16, 1, 1)))
    print(f"{GROOVES} V-grooves, {len(vertices)} vertices, {len(faces)} triangles")


if __name__ == "__main__":
    generate()
