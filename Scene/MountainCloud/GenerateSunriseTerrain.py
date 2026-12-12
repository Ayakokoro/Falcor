"""Create an original, watertight alpine terrain and a diffuse map for the sunrise scene.

Run with Python, NumPy and SciPy. Coordinates are y-up with the camera on the
positive z side. The ridge network is in world units so changing either output
resolution keeps the composition and UV mapping fixed.
"""

import argparse
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


ROOT = Path(__file__).resolve().parents[2]
WIDTH, DEPTH, FLOOR = 12., 11., -.1

# Each profile is a chain of (x, z, elevation) control points with a characteristic
# cross-slope. Shared summits fan into several distinct, irregular buttresses.
SUMMIT = (-1.65, -.70, 3.08)
EAST = (2.43, .16, 2.48)
RIDGES = [
    (1.56, [(-5.7, -2.7, 1.52), (-4.03, -1.93, 2.06), (-3.55, -1.28, 1.83),
            (-2.83, -1.13, 2.28), (-2.43, -.93, 2.08), (-2.07, -.98, 2.38),
            SUMMIT, (-1.20, -.29, 2.12), (-.96, .06, 2.01), (-.39, .73, .96)]),
    (1.93, [SUMMIT, (-1.87, -.21, 2.16), (-1.75, .33, 1.98), (-2.08, 1.27, 1.27)]),
    (1.80, [SUMMIT, (-1.37, -1.33, 2.03), (-.72, -2.05, 1.35)]),
    (1.35, [(-2.83, -1.13, 2.28), (-3.14, -.42, 1.88), (-2.79, .27, 1.62), (-2.73, 1.14, .89)]),
    (1.17, [(-5.11, .21, 2.02), (-4.49, .47, 1.79), (-4.06, .82, 1.87), (-3.17, 1.96, 1.04)]),
    (1.57, [(.77, -1.02, .99), (1.61, -.46, 1.67), (1.86, -.36, 1.56),
            EAST, (2.96, .19, 1.85), (3.25, .01, 2.01), (3.56, -.36, 1.59),
            (4.34, -.74, 1.95), (5.21, -.31, 1.81)]),
    (1.68, [EAST, (2.19, .86, 1.65), (2.31, 1.17, 1.58), (1.54, 2.03, .84)]),
    (1.45, [EAST, (3.01, -.96, 1.56), (2.71, -1.64, 1.24)]),
    (1.29, [(-5.21, -3.66, 2.11), (-4.63, -3.82, 1.85), (-3.76, -4.20, 2.29),
            (-2.02, -3.68, 1.53), (-.86, -4.09, 1.91), (-.24, -3.71, 1.46),
            (.53, -4.14, 1.55), (1.49, -3.47, .87), (2.14, -3.96, 1.04),
            (3.77, -3.11, 2.24), (4.04, -3.44, 2.11), (5.23, -3.81, 2.33)]),
    (.97, [(-4.50, 2.76, 1.91), (-2.54, 2.83, 1.77), (-1.85, 3.36, 1.53),
           (-1.43, 3.77, 1.62), (-.78, 4.32, 1.18), (-.08, 5.54, 1.13)]),
    (1.26, [(4.52, 1.52, 1.86), (3.51, 2.57, 1.54), (2.54, 2.69, 1.74),
            (1.83, 3.58, 1.37), (1.17, 4.09, 1.55), (.60, 4.60, 1.32), (.47, 5.6, .61)]),
]


def noise(x, z, seed):
    lattice = np.random.default_rng(seed).normal(size=(256, 256)).astype(np.float32)
    return map_coordinates(lattice, (z, x), mode="grid-wrap")


def smooth(t):
    a = np.clip(t, 0., 1.)
    return a * a * (3. - 2. * a)


def elevation(n, seed):
    x, z = np.meshgrid(np.linspace(-WIDTH/2, WIDTH/2, n), np.linspace(-DEPTH/2, DEPTH/2, n))
    # Distort the coordinates continuously across all adjoining ridges.
    u, v = x.copy(), z.copy()
    for i, scale in enumerate([1.06, .51, .24, .11]):
        u += .135 * scale * noise(x / scale, z / scale, seed + i)
        v += .130 * scale * noise(z / scale, -x / scale, seed + i + 4)
    h = np.zeros_like(x)
    for slope, profile in RIDGES:
        for (ax, az, y), (bx, bz, top) in zip(profile, profile[1:]):
            length = np.hypot(bx - ax, bz - az)
            dx, dz = (bx - ax) / length, (bz - az) / length
            rise = (top - y) / length
            cross = np.abs((u - ax) * dz - (v - az) * dx)
            along = (u - ax) * dx + (v - az) * dz
            # Maximize the sloped ridge height minus the distance to its spine.
            k = max(slope, abs(rise) + .05)
            t = np.clip(along + cross * rise / np.sqrt(k * k - rise * rise), 0., length)
            h = np.maximum(h, y + t * rise - k * np.hypot(cross, along - t))
    # Broad talus at the feet, sharp facets above. Fractures follow local drainage.
    h = .16 + .92 * h + .13 * np.sin(h * 1.25)
    gz, gx = np.gradient(gaussian_filter(h, .12 * n / WIDTH), DEPTH / (n-1), WIDTH / (n-1))
    strength = .24 + .76 * smooth((h - .45) / .98)
    for i, scale in enumerate([.70, .34, .17, .083, .043]):
        u = x + .14 * scale * gx
        v = z + .14 * scale * gz
        furrow = np.abs(noise(u / scale, v / scale, seed + 9 + i))
        h += strength * scale**.88 * .14 * (.67 - furrow)
    # Taper the outer rim so the sides stay below the horizon.
    edge = np.minimum(WIDTH / 2 - abs(x), DEPTH / 2 - abs(z))
    h = .08 + smooth(edge / .68) * np.maximum(.04, h - .08)
    return x, h, z


def texture(height, size, seed):
    n = len(height)
    # A top-down TGA and OBJ's bottom-up v coordinate meet at the front rim.
    t = (np.arange(size, dtype=np.float32) + .5) / size
    u, v = np.meshgrid(t, t[::-1])
    h = map_coordinates(height.astype(np.float32), (v * (n - 1), u * (n - 1)), order=3, mode="nearest")
    x, z = (u - .5) * WIDTH, (v - .5) * DEPTH
    gz, gx = np.gradient(h, DEPTH / size, WIDTH / size)
    slope = np.hypot(gx, gz)
    mottling = noise(x * 3, z * 3, seed)
    coarse = noise(x * 11, z * 11, seed + 1)
    fine = noise(x * 46, z * 46, seed + 2)
    grain = noise(x * 108, z * 108, seed + 3)
    # Bedded rock and mineral inclusions. There is no directional lighting in this map.
    strata = h + .26 * x - .14 * z + .022 * coarse + .06 * mottling
    seams = noise(strata * 19, (x + z) * 4, seed + 4)
    tone = 102 + 12 * mottling + 9 * coarse + 13 * fine + 7 * grain + 15 * seams
    tone -= 30 * smooth((-seams - .76) / .6)
    rock = tone[..., None] * np.array([1.04, .997, .96], dtype=np.float32)
    moss = smooth((1.44 - h + .08 * coarse) / .33) * smooth((1.32 - slope) / .95)
    rock *= 1. - moss[..., None] * np.array([.31, .21, .41], dtype=np.float32)
    drift = .10 * mottling + .062 * coarse + .044 * fine + .020 * grain
    snow = smooth((h - 1.36 + drift) / .46) * smooth((1.16 + .90 * (h - 1.65) - slope + 2.5 * drift) / .54)
    ice = (219 + 4 * fine + 6 * seams)[..., None] * np.array([.97, 1., 1.04], dtype=np.float32)
    albedo = rock + (ice - rock) * snow[..., None]
    return np.clip(albedo, 26, 250).astype(np.uint8)


def mesh(x, h, z):
    n = len(h)
    top = np.stack((x, h, z), axis=-1).reshape(-1, 3)
    ids = np.arange(n * n).reshape(n, n)
    a = ids[:-1, :-1].ravel()
    b, c, d = a + 1, a + n, a + n + 1
    y = h.ravel()
    split = np.abs(y[a] - y[d]) < np.abs(y[b] - y[c])
    upper = np.stack((a, c, np.where(split, d, b), np.where(split, a, b), np.where(split, d, c), np.where(split, b, d)), axis=1)
    rim = np.concatenate((ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]))
    base = top[rim].copy()
    base[:, 1] = FLOOR
    vertices = np.vstack((top, base, [0., FLOOR, 0.]))
    bottom = np.arange(len(base)) + len(top)
    nxt, after = np.roll(rim, -1), np.roll(bottom, -1)
    border = np.stack((nxt, rim, bottom, nxt, bottom, after, np.full_like(rim, len(vertices)-1), after, bottom), axis=1)
    return vertices, np.vstack((upper.reshape(-1, 3), border.reshape(-1, 3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/sunrise")
    parser.add_argument("--nodes", type=int, default=321)
    parser.add_argument("--texture", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=348)
    args = parser.parse_args()
    if args.nodes < 3 or not 2 <= args.texture <= 65535:
        parser.error("Choose at least three nodes and a texture width from 2 through 65535.")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "SunriseTerrain"
    x, h, z = elevation(args.nodes, args.seed)
    positions, triangles = mesh(x, h, z)
    uv = positions[:, [0, 2]] / [WIDTH, DEPTH] + .5
    with path.with_suffix(".obj").open("w", encoding="ascii", newline="\n") as out:
        out.write(f"mtllib {path.name}.mtl\no {path.name}\n")
        np.savetxt(out, positions, fmt="v %.7f %.7f %.7f")
        np.savetxt(out, uv, fmt="vt %.8f %.8f")
        out.write("usemtl Granite\n")
        np.savetxt(out, np.repeat(triangles + 1, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
    path.with_suffix(".mtl").write_text(f"newmtl Granite\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {path.name}.tga\n", encoding="ascii")
    albedo = texture(h, args.texture, args.seed + 30)
    with path.with_suffix(".tga").open("wb") as out:
        out.write(struct.pack("<BBB9xHHBB", 0, 0, 2, args.texture, args.texture, 24, 32))
        out.write(albedo[..., ::-1].tobytes())
    print(path, len(positions), "vertices,", len(triangles), "triangles. Peak", positions[np.argmax(h)])


if __name__ == "__main__":
    main()
