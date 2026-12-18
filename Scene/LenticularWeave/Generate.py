"""Original two-print textile sampler and controlled spectral fit of its height field."""
from collections import Counter
import argparse
import json
from pathlib import Path
import shutil
import struct
import sys
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build" / "LenticularWeave"
SCENE = HERE / "LenticularWeave.pyscene"
FIELD = OUT / "LenticularWeave.gpis"
WIDTH, HEIGHT, THICKNESS = 2., 1.25, .02
FOLDS, YARNS = 400, 6
GRID = .01
YARN_SLOPE = .85
WEAVE = struct.Struct("<4sII6f")


def write_png(path, rgb):
    """Write a display buffer without optional image packages."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an RGB8 display buffer")
    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def linear(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255.
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def display(rgb):
    x = np.clip(rgb[..., :3], 0., 1.)
    return np.rint(255 * np.where(x < .0031308, 12.92*x, 1.055*x**(1/2.4) - .055)).astype(np.uint8)


def panel(right):
    """Paint the two original prints in flat fabric coordinates."""
    y, x = np.mgrid[:500, :800] + .5
    ink, cream = (18, 30, 67), (255, 238, 198)
    cobalt, melon, maize, jade = (32, 78, 210), (245, 72, 54), (255, 187, 33), (41, 174, 164)
    bg, fg = (melon, cobalt) if right else (cobalt, melon)
    rgb = np.empty((*x.shape, 3), dtype=np.uint8)
    rgb[:] = ink

    def box(x0, y0, x1, y1):
        return (x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)

    def disk(cx, cy, r):
        return (x-cx)**2 + (y-cy)**2 <= r*r

    def stroke(x1, y1, x2, y2, r):
        dx, dy = x2-x1, y2-y1
        t = np.clip(((x-x1)*dx + (y-y1)*dy)/(dx*dx + dy*dy), 0., 1.)
        return disk(x1 + t*dx, y1 + t*dy, r)

    # An eye, stitched in opposite states on the two facets.
    rgb[box(12, 12, 464, 304)] = bg
    q = (x-238)/187
    arch = 1 - q*q
    if not right:
        rgb[np.abs(y-162) < 97*arch] = ink
        rgb[np.abs(y-162) < 80*(arch-.069)] = cream
        rgb[disk(238, 162, 74)] = ink
        rgb[disk(238, 162, 56)] = jade
        rgb[disk(238, 162, 34)] = ink
        rgb[disk(222, 144, 13)] = cream
        for j in range(-2, 3):
            cx = 238 + 55*j
            cy = 162 - 97*(1-(55*j/187)**2)
            rgb[stroke(cx, cy+6, cx+9*j, cy-25, 8)] = ink
    else:
        for j in range(-3, 4):
            cx = 238 + 49*j
            cy = 119 + 75*(1-(49*j/187)**2)
            rgb[stroke(cx, cy-2, cx+10*j, cy+40, 9)] = ink
        rgb[(np.abs(y-119-75*arch) < 14) & (np.abs(q) <= 1)] = ink
        rgb[(np.abs(y-87-75*arch) < 6) & (np.abs(q) <= 1)] = cream

    # A mirrored arrow and independent colour changes.
    rgb[box(474, 12, 788, 304)] = maize if right else jade
    rgb[disk(631, 158, 123)] = ink
    dx = (x-631)*(1 if right else -1)
    arrow = ((np.abs(y-158) < 21) & (dx > -86) & (dx < 50))
    arrow |= (np.abs(dx+np.abs(y-158)-66) < 28) & (np.abs(y-158) < 80)
    rgb[arrow & disk(631, 158, 105)] = cream

    # Motifs change independently of the large colour blocks.
    strip = box(12, 314, 464, 488)
    rgb[strip] = cream
    if right:
        rgb[strip & (((x + .65*y) % 72) < 29)] = fg
    else:
        for i in range(6):
            for j in range(2):
                rgb[disk(51+75*i, 362+78*j, 25)] = fg
    strip = box(474, 314, 788, 488)
    rgb[strip] = jade if right else maize
    offset = 14*np.sin((x-480)*np.pi/48) if right else 0.
    rgb[strip & (((y-offset-318) % 44) < 17)] = ink
    return rgb


def atlas():
    return np.concatenate([panel(False), panel(True)], axis=1)


def profile(folds=FOLDS, yarns=YARNS, fold_slope=1., yarn_slope=YARN_SLOPE):
    """Sample all breakpoints of the two triangular waves exactly."""
    if folds < 1 or yarns < 2 or yarns % 2 or fold_slope <= 0 or yarn_slope < 0:
        raise ValueError("Use positive folds, even yarn count, and nonnegative yarn slope")
    i = np.arange(2 * folds * yarns + 1)
    pitch = WIDTH / folds
    x = WIDTH * (i / (2*folds*yarns) - .5)
    main = pitch * fold_slope * (.25 - np.abs(i % (2*yarns)/(2*yarns) - .5))
    yarn = (pitch / yarns) * yarn_slope * (.5*(i % 2) - .25)
    y = main + yarn
    if abs(y).max() >= THICKNESS / 2:
        raise ValueError("Pleats must fit inside the mean-field domain")
    return x, y, i[:-1] // yarns % 2


def fit(x, y, yarns=YARNS, eta=.02, beta=9.):
    """Fit the first two spectral moments of the centered profile per band.

    Use the known seam indices. The yarn height at these seams is constant,
    so centering their linear interpolation recovers the coarse profile.
    The observations are uniform in projected X, not surface area.
    """
    dx = np.diff(x)
    w = dx / dx.sum()

    def center(h):
        return h - np.dot(w, (h[1:] + h[:-1]) / 2.)

    def moments(h):
        a, b = h[:-1], h[1:]
        return np.dot(w, (a*a + a*b + b*b)/3.), np.dot(w, (np.diff(h)/dx)**2)

    main = center(np.interp(x, x[::yarns], y[::yarns]))
    fine = center(y) - main
    v, g = moments(center(y))
    vl, gl = moments(main)
    vs, gs = moments(fine)
    if not np.allclose([vl+vs, gl+gs], [v, g], rtol=1e-8, atol=1e-18):
        raise ValueError("The two bands must be orthogonal in height and slope")
    if not (0 < eta <= 1 and beta > 0 and vl > 0 and gl > 0):
        raise ValueError("Invalid fit")
    ell_l = (vl/gl)**.5
    ell_s = (vs/gs)**.5 if gs > 1.e-15 else ell_l
    if gs <= 1.e-15:
        vs = gs = 0.
    return dict(sigma=v**.5, ell=(v/g)**.5, ell_s=ell_s, ell_l=ell_l,
                short_variance=vs/v, slope_l=gl**.5, slope_s=gs**.5, fold_fraction=gl/g,
                eta=eta, beta=beta)


def write_mesh(path, x, y, sides, pixels):
    """Closed extrusion with split UVs and flat normals at print seams."""
    vertices, coords, faces = [], [], []
    normals, edges = {}, Counter()
    h, w = pixels.shape[:2]
    for px, py in zip(x, y):
        for height in (py, -THICKNESS):
            for z in (-HEIGHT/2, HEIGHT/2):
                vertices.append((px, height, z))

    def quad(a, b, c, d, side=None):
        points = np.array([vertices[i] for i in (a, b, c)])
        n = np.cross(points[1]-points[0], points[2]-points[0])
        key = tuple(np.round(n / np.linalg.norm(n), 7))
        ni = normals.setdefault(key, len(normals) + 1)
        uv = []
        for index in (a, b, c, d):
            px, _, pz = vertices[index]
            if side is not None:
                u = (side*(w//2) + .5 + (px/WIDTH+.5)*(w//2-1))/w
                v = (.5 + (pz/HEIGHT+.5)*(h-1))/h
                coords.append(f"vt {u:.10f} {1.-v:.10f}")
            else:
                # Keep side and backing footprints within the dark border.
                coords.append(f"vt {(2 + len(uv)//2)/w:.10f} {1.-(2 + int(len(uv) in (1,2)))/h:.10f}")
            uv.append(len(coords))
        for tri in ((0, 1, 2), (0, 2, 3)):
            ids = [(a, b, c, d)[j] for j in tri]
            edges.update(zip(ids, ids[1:]+ids[:1]))
            faces.append("f " + " ".join(f"{i+1}/{uv[j]}/{ni}" for i, j in zip(ids, tri)))

    for i, side in enumerate(sides):
        a = 4*i
        quad(a, a+1, a+5, a+4, side)
        quad(a+2, a+6, a+7, a+3)
        quad(a+2, a, a+4, a+6)
        quad(a+3, a+7, a+5, a+1)
    quad(2, 3, 1, 0)
    a = 4*len(sides)
    quad(a+2, a, a+1, a+3)
    if any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
        raise ValueError("Non-manifold mesh")
    lines = ["mtllib LenticularWeave.mtl", "o LenticularWeave"]
    lines += [f"v {px:.10g} {py:.10g} {pz:.10g}" for px, py, pz in vertices]
    lines += coords
    lines += [f"vn {a} {b} {c}" for a, b, c in normals]
    lines += ["s off", "usemtl LenticularWeave", *faces]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return len(faces)


def write_field(path, params, pixels, step=GRID):
    sys.path.insert(0, str(HERE.parent / "TungstenGPIS"))
    from CheckLOD import FILE, OBJECT, blosc
    from PrepareDragonScale import encode_sigma

    dll = blosc()
    nx, ny, nz = np.rint(np.array([WIDTH, 2*THICKNESS, HEIGHT])/step).astype(int)
    if ny % 4 or not np.allclose(step*np.array([nx, ny, nz]), [WIDTH, 2*THICKNESS, HEIGHT]):
        raise ValueError("Grid must align with faces and midline")
    y = np.arange(ny+1)*step - 1.5*THICKNESS
    # An implicit height field, including a backing. The ray domain clips
    # the side edges. Statistics are evaluated on the front interior only.
    mean = np.broadcast_to(np.maximum(y, -THICKNESS-y)[None, :, None], (nz+1, ny+1, nx+1)).astype("<f2")
    sigma, ell = params["sigma"], params["ell"]
    h, w = pixels.shape[:2]
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[..., :3] = pixels
    with path.open("wb") as stream:
        stream.write(FILE.pack(0x31535047, 1, -.05))
        stream.write(OBJECT.pack(*mean.shape[::-1], 1, 1, 1, 1, 1, 1,
                                 -WIDTH/2, y[0], -HEIGHT/2, step, ell, ell, 1., 1., 1., 1., 0., 0))
        for grid in (mean, np.full((1, 1, 1), sigma, "<f4"), np.full((1, 1, 1), ell, "<f4")):
            for z in range(0, len(grid), 8):
                stream.write(encode_sigma(np.ascontiguousarray(grid[z:z+8]), dll, threads=1))
        stream.write(WEAVE.pack(b"LWV1", w//2, h, params["ell_s"], params["ell_l"],
                                params["short_variance"], params["eta"], params["slope_l"], params["beta"]))
        # Keep the packaged Blosc blocks in deterministic file order.
        stream.write(encode_sigma(rgba, dll, threads=1))


def asset_dir(yarn_slope):
    if not np.isfinite(yarn_slope) or yarn_slope < 0.:
        raise ValueError("Yarn slope must be finite and nonnegative")
    suffix = str(int(yarn_slope)) if float(yarn_slope).is_integer() else str(float(yarn_slope))
    return OUT if yarn_slope == YARN_SLOPE else OUT / f"yarn-{suffix}"


def generate(mesh=True, yarn_slope=YARN_SLOPE):
    dest = asset_dir(yarn_slope)
    dest.mkdir(parents=True, exist_ok=True)
    pixels = atlas()
    x, y, sides = profile(yarn_slope=yarn_slope)
    if mesh:
        assets = HERE if dest == OUT else dest
        if assets != HERE:
            for source in (SCENE, SCENE.with_suffix(".mtl")):
                shutil.copyfile(source, assets / source.name)
        write_png(assets / "Albedo.png", pixels)
        triangles = write_mesh(assets / "LenticularWeave.obj", x, y, sides, pixels)
        print(f"{FOLDS} folds, {YARNS} yarn ridges per fold, {triangles} triangles")
    params = fit(x, y)
    write_field(dest / FIELD.name, params, pixels)
    meta = dict(params, folds=FOLDS, yarns=YARNS, pitch=WIDTH/FOLDS, voxel=GRID)
    (dest / "fit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-only", action="store_true")
    parser.add_argument("--package", action="store_true", help="Refresh both compact Mogwai assets in the scene folder")
    parser.add_argument("--yarn-slope", type=float, default=YARN_SLOPE)
    args = parser.parse_args()
    if args.package:
        for slope, name in ((YARN_SLOPE, FIELD.name), (2., "LenticularWeaveStrong.gpis")):
            generate(not args.field_only, slope)
            shutil.copyfile(asset_dir(slope) / FIELD.name, HERE / name)
    else:
        generate(not args.field_only, args.yarn_slope)
