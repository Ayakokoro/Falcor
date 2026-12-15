"""Recreate the two open checkerboard meshes and their constant-color UV patches."""
from pathlib import Path
from math import atan2, cos, radians, sin
import struct
import zlib


HERE = Path(__file__).resolve().parent
# Local axes are the horizontal tangent (nz, 0, -nx) and world up.
BOARDS = (
    # name, cell count, bottom center, side, normal
    ("Red", 5, (0., -.230213, 0.), 2.30213, (-.98764, 0, .15671)),
    # The green panel hangs above the floor. Its plane intersects the red
    # panel at the right edge of the central red column in the paper view.
    ("Green", 11, (-.06363, .10, .22691), 1.87594, (0, 0, 1)),
)
SWATCHES = ((127, 0, 0), (0, 144, 0))


def crossed_boards(angle=10.):
    """Two 32² masks folded symmetrically around a shared vertical line."""
    if not 0. < angle < 90.:
        raise ValueError("The crossing angle must be between 0 and 90 degrees, exclusive.")
    # The horizontal bisector faces the same camera as the original scene.
    yaw = atan2(-1.222, 1.844)
    side, count = 2., 32
    result = []
    for name, sign in (("Red", -1), ("Green", 1)):
        theta = yaw + sign*radians(angle)*.5
        nx, nz = sin(theta), cos(theta)
        # With an even tile count, a centered hinge would run along tile edges.
        # Offset both masks by half a tile so it cuts through column 15.
        shift = .5*side/count
        result.append((name, count, (shift*nz, .1, -shift*nx), side, (nx, 0., nz)))
    return tuple(result)


def write_png(path, width, height, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    row = 3 * width
    if len(pixels) != row * height:
        raise ValueError("Expected 8-bit RGB pixels")
    data = b"".join(b"\0" + pixels[i:i+row] for i in range(0, len(pixels), row))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(data, 9)) + chunk(b"IEND", b""))


def panels(boards=BOARDS, parity=(0, 0)):
    """Each occupied cell contributes one two-sided quad. Holes have no geometry."""
    for k, (_, count, (x, base, z), side, (nx, _, nz)) in enumerate(boards):
        cell = side / count
        for j in range(count):
            # Clip the bottom half of the lowest red row at the receiver.
            lo = max(0., base + j * cell)
            hi = base + (j + 1) * cell
            for i in range((j+parity[k]) % 2, count, 2):
                a = (i - .5 * count) * cell
                b = (i + 1 - .5 * count) * cell
                uv = [(a, lo), (b, lo), (b, hi), (a, hi)]
                yield k, [(x + nz*h, y, z - nx*h) for h, y in uv]


def generate(folder=HERE, boards=BOARDS, parity=(0, 0)):
    lines = ["# Two opaque, two-sided open panels. The receiver is separate.",
             "mtllib Checkerboards.mtl", "o Checkerboards"]
    for k, (*_, normal) in enumerate(boards):
        lines.append("vn %g %g %g" % normal)
        # One texel of UV extent keeps even the lowest LOD within one patch.
        for du, dv in ((-1,-1), (1,-1), (1,1), (-1,1)):
            lines.append(f"vt {.25 + .5*k + du/128:.8f} {.5 + dv/64:.8f}")
    lines += ["s off", "usemtl Boards.doublesided"]
    counts = [0, 0]
    for q, (k, corners) in enumerate(panels(boards, parity)):
        if not counts[k]:
            lines.append("g " + boards[k][0])
        counts[k] += 1
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x,y,z in corners]
        for tri in ((1,2,3), (1,3,4)):
            lines.append("f " + " ".join(f"{4*q+i}/{4*k+i}/{k+1}" for i in tri))
    (folder/"Checkerboards.obj").write_text("\n".join(lines) + "\n", encoding="ascii")
    row = b"".join(bytes(rgb) * 32 for rgb in SWATCHES)
    write_png(folder/"Albedo.png", 64, 32, row*32)
    print(f"{counts[0]} red and {counts[1]} green tiles, {2*sum(counts)} triangles")


if __name__ == "__main__":
    generate()
