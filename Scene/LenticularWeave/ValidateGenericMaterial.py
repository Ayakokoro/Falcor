"""Diagnostic of a fitted JGP1 material on independent, true front-face hits.

Only the validation rays and ground truth use the original mesh. The fitted
decoder sees position, the two SDF residuals and their world gradients.
Reuses the visible-interval quadrature from Scene/LenticularWeave/Reference.py.
No Falcor device, generator profile, print selector or fit is invoked here.
"""

from __future__ import annotations
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import sys
import time
import zlib

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy import ndimage
from scipy.special import expit

SCENE = Path(__file__).resolve().parent
ROOT = SCENE.parents[1]
HERE = ROOT / "build" / "LenticularWeave" / "GenericProbe"
sys.path[:0] = [str(SCENE), str(ROOT / "scripts")]
import JointGPIS as joint  # noqa: E402
from Generate import display, linear, write_png  # noqa: E402
from Reference import envelope  # noqa: E402
from Report import mask  # noqa: E402

HEIGHT, WIDTH = 140, 224
DISTANCE, SPAN = 20.0, 1.4  # camera in RenderGPIS.py without importing Falcor


def read_png(path):
    """The two OBJ exports contain RGB8 images with unfiltered PNG scanlines."""
    raw = path.read_bytes()
    w, h, bits, color, _, _, interlace = struct.unpack_from(">IIBBBBB", raw, 16)
    assert (bits, color, interlace) == (8, 2, 0)
    i, blocks = 8, []
    while i < len(raw):
        length, tag = struct.unpack_from(">I4s", raw, i)
        if tag == b"IDAT":
            blocks.append(raw[i + 8 : i + 8 + length])
        i += length + 12
    rows = np.frombuffer(zlib.decompress(b"".join(blocks)), np.uint8).reshape(h, 1 + 3 * w)
    assert not rows[:, 0].any()
    return linear(rows[:, 1:].reshape(h, w, 3))


def read_front(folder):
    """Read the actual extruded triangle pairs, including the split OBJ UVs."""
    v, vt, faces = [], [], []
    with (folder / "LenticularWeave.obj").open(encoding="utf8") as stream:
        for line in stream:
            if line.startswith("v "):
                v.append(line.split()[1:4])
            elif line.startswith("vt "):
                vt.append(line.split()[1:3])
            elif line.startswith("f "):
                faces.append([p.split("/")[:2] for p in line.split()[1:]])
    faces = np.asarray(faces, np.int32) - 1
    triangles = np.asarray(v, np.float64)[faces[..., 0]]
    norms = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    front = np.flatnonzero(norms[:, 1] > 0)
    a, b = front[::2], front[1::2]
    np.testing.assert_array_equal(faces[a][:, [0, 2]], faces[b][:, [0, 1]])
    quads = np.column_stack((faces[a], faces[b, 2:3]))
    xyz = np.asarray(v, np.float64)[quads[..., 0]]
    uv = np.asarray(vt, np.float64)[quads[..., 1]]
    # A visible strip represents exactly two coplanar triangles with affine UV.
    np.testing.assert_allclose(xyz[:, 0, :2], xyz[:, 1, :2])
    np.testing.assert_allclose(xyz[:, 2, :2], xyz[:, 3, :2])
    np.testing.assert_allclose(xyz[1:, 0], xyz[:-1, 3])
    np.testing.assert_allclose(uv[:, [0, 2], 0], uv[:, [1, 3], 0])
    np.testing.assert_allclose(uv[:, [0, 1], 1], uv[:, [3, 2], 1])
    np.testing.assert_allclose(np.ptp(xyz[..., 2], axis=0), 0.0)
    assert np.all(xyz[:, 0, 0] < xyz[:, 3, 0])
    assert xyz[0, 0, 2] < xyz[0, 1, 2]
    normals = norms[a] / np.linalg.norm(norms[a], axis=1)[:, None]
    return xyz, uv, normals, read_png(folder / "Albedo.png")


def front_slab(fine, n, y_range, origin_y, h):
    """Same as JointGPIS.project, evaluating only relevant Y rows with full filter halo."""
    scale = (len(fine) - 1) / (n - 1)
    assert scale >= 1
    lo, hi = np.floor((np.asarray(y_range) - origin_y) / h).astype(int)
    hi += 1
    assert 0 <= lo < hi < n
    if len(fine) == n:
        return np.ascontiguousarray(fine[:, lo : hi + 1, :]), lo
    sigma = 0.35 * np.sqrt(scale**2 - 1)
    halo = int(4 * sigma + 0.5)
    first = max(0, int(np.floor(lo * scale)) - halo)
    stop = min(len(fine), int(np.ceil(hi * scale)) + halo + 1)
    smooth = ndimage.gaussian_filter(fine[:, first:stop, :], sigma, mode="nearest")
    q = np.arange(n) * scale
    coords = np.array(np.meshgrid(q, np.arange(lo, hi + 1) * scale - first, q, indexing="ij"))
    return ndimage.map_coordinates(smooth, coords, order=1, prefilter=False), lo


def read_material(path, n, expected_origin, h, slab):
    """Unpack only the front material region. Validate decoded mean against the JSM projection."""
    dll = ct.CDLL(str(joint.BIN / ("blosc.dll" if sys.platform == "win32" else "libblosc.so")))
    decode = dll.blosc_decompress_ctx
    decode.argtypes = (ct.c_char_p, ct.c_void_p, ct.c_size_t, ct.c_int)
    mean, lo = slab
    with path.open("rb") as src:

        def read(fmt):
            return fmt.unpack(src.read(fmt.size))

        def blocks(count, stride, dtype):
            first = 0
            while first < count:
                (size,) = read(struct.Struct("<I"))
                frame = src.read(size)
                assert len(frame) == size
                (length,) = struct.unpack_from("<I", frame, 4)
                rows, tail = divmod(length, stride * np.dtype(dtype).itemsize)
                assert not tail and 0 < rows <= count - first
                a = np.empty((rows, stride), dtype)
                if decode(frame, a.ctypes.data, a.nbytes, 1) != a.nbytes:
                    raise IOError("Invalid Blosc frame")
                yield first, first + rows, a
                first += rows

        magic, count, _ = read(joint.FILE)
        obj = read(joint.OBJECT)
        active, *_ = read(joint.JOINT)
        assert magic == b"JGP1" and count == 1 and obj[:3] == (n, n, n)
        np.testing.assert_allclose(obj[9:12], expected_origin, atol=1.0e-7)
        np.testing.assert_allclose(obj[12], h, rtol=1.0e-6)
        extent = (n + 3) // 4
        slots = np.full(active, -1, np.int32)
        for start, end, pages in blocks(extent**3, 5, "<u4"):
            keep = np.flatnonzero(pages[:, 1] | pages[:, 2])
            words = np.ascontiguousarray(pages[keep, 1:3]).view("u1")
            flags = np.unpackbits(words, axis=1, bitorder="little")
            block, local = np.nonzero(flags)
            if not len(block):
                continue
            k = start + keep[block]
            x = 4 * (k % extent) + local % 4
            y = 4 * ((k // extent) % extent) + local // 4 % 4 - lo
            z = 4 * (k // (extent * extent)) + local // 16
            valid = (y >= 0) & (y < mean.shape[1])
            base = int(pages[0, 0])
            address = (z * mean.shape[1] + y) * n + x
            slots[base : base + len(k)][valid] = address[valid]

        for start, end, geo in blocks(active, 16, "<f4"):
            ids = slots[start:end]
            valid = ids >= 0
            np.testing.assert_allclose(geo[valid, 0], mean.ravel()[ids[valid]], atol=2.0e-7, rtol=1.0e-6)
        # First 27 values are the 3 intercepts and 8 x 3 RGB slopes.
        # The last channel accumulates the available trilinear weight.
        coeff = np.zeros((mean.size, 28), np.float32)
        for start, end, mat in blocks(active, 36, "<f2"):
            ids = slots[start:end]
            valid = ids >= 0
            coeff[ids[valid], :27] = mat[valid, 3:30]
            coeff[ids[valid], 27] = 1.0
        assert not src.read(1)
    return coeff.reshape(*mean.shape, 28)


def strip_jet(slab, h, xy, coeff=None):
    """Collapse XY once per projected segment, retaining the exact Z derivative."""
    volume, lo = slab
    x, y = (xy / h).T
    y = y - lo
    i = np.floor(x).astype(np.int32)
    j = np.floor(y).astype(np.int32)
    assert i.min() >= 0 and i.max() + 1 < volume.shape[2]
    assert j.min() >= 0 and j.max() + 1 < volume.shape[1]
    a, b = x - i, y - j
    values = np.zeros((len(x), len(volume), 3))
    if coeff is not None:
        terms = np.zeros((len(x), len(volume), 28))
    for east in (0, 1):
        for north in (0, 1):
            wx, wy = (a if east else 1 - a), (b if north else 1 - b)
            weights = np.column_stack((wx * wy, (2 * east - 1) * wy / h, (2 * north - 1) * wx / h))
            addr = (slice(None), j + north, i + east)
            values += volume[addr].T[..., None] * weights[:, None, :]
            if coeff is not None:
                terms += coeff[addr].transpose(1, 0, 2) * weights[:, None, :1]
    return (values, terms) if coeff is not None else values


def lerp_z(nodes, h, rel_z, derivative):
    t = rel_z / h
    k = np.minimum(np.floor(t).astype(np.int32), nodes.shape[1] - 2)
    assert k.min() >= 0 and t.max() <= nodes.shape[1] - 1
    a = np.arange(len(nodes))[:, None]
    left = nodes[a, k]
    delta = nodes[a, k + 1] - left
    value = left + (t - k)[..., None] * delta
    if derivative:
        value = np.concatenate((value, delta[..., :1] / h), axis=2)
    return value


class Decoder:
    def __init__(self, field, source, n, y_range):
        self.origin, step, fine, _ = joint.observations(source)
        world = (len(fine) - 1) * step
        mid_n = min(2 * n - 1, len(fine))
        self.h, self.mid_h = world / (n - 1), world / (mid_n - 1)
        self.coarse = front_slab(fine, n, y_range, self.origin[1], self.h)
        self.mid = front_slab(fine, mid_n, y_range, self.origin[1], self.mid_h)
        self.coeff = read_material(field, n, self.origin, self.h, self.coarse)
        self.minimum = 1.0

    def __call__(self, points, normal, z):
        xy = points - self.origin[:2]
        rel_z = z - self.origin[2]
        coarse, terms = strip_jet(self.coarse, self.h, xy, self.coeff)
        mid = strip_jet(self.mid, self.mid_h, xy)
        c = lerp_z(coarse, self.h, rel_z, True)
        m = lerp_z(mid, self.mid_h, rel_z, True)
        # The exact geometric normal is the fine SDF gradient on a face interior.
        # Use the very same feature order and h normalization as joint.bake.
        x = np.empty((*z.shape, 9))
        x[..., 0] = 1.0
        x[..., 1:5] = -m
        x[..., 2:5] += normal[:, None, :]
        x[..., 5:9] = m - c
        x[..., 1] /= self.h
        x[..., 5] /= self.h
        mat = lerp_z(terms, self.h, rel_z, False)
        mass = mat[..., 27]
        self.minimum = min(self.minimum, mass.min())
        if mass.min() <= 0:
            raise ValueError("No JGP1 node covers a triangle point. Check the paired JSM and model.")
        B = mat[..., :27].reshape(*z.shape, 9, 3)
        logit = np.einsum("ijk,ijkc->ijc", x, B) / mass[..., None]
        return expit(logit.clip(-20.0, 20.0))


def samples(front, degrees, order):
    """Perspective-correct Gauss points on the visible intervals of actual OBJ triangles."""
    xyz, uv, normals, texture = front
    a = np.deg2rad(degrees)
    s, c = np.sin(a), np.cos(a)
    f = HEIGHT * DISTANCE / SPAN
    x, y = np.vstack((xyz[:, 0, :2], xyz[-1, 3, :2])).T
    depth = DISTANCE - s * x - c * y
    u = f * (c * x - s * y) / depth
    start, length = envelope(u, s)
    q, w = np.polynomial.legendre.leggauss(order)
    take = np.flatnonzero(length > 0)
    reps = np.maximum(1, np.ceil(length[take] / 0.12).astype(int))
    idx = np.repeat(take, reps)
    offset = np.arange(len(idx)) - np.repeat(np.cumsum(reps) - reps, reps)
    width = length[idx] / np.repeat(reps, reps)
    v = (start[idx, None] + width[:, None] * (offset[:, None] + 0.5 * (q + 1))).ravel()
    mass = (0.5 * width[:, None] * w).ravel()
    face = np.repeat(idx, order)
    t = (v - u[face]) / (u[face + 1] - u[face])
    t = t * depth[face] / ((1.0 - t) * depth[face + 1] + t * depth[face])
    pt = xyz[face, 0, :2] + t[:, None] * (xyz[face, 3, :2] - xyz[face, 0, :2])
    zfac = (depth[face] + t * (depth[face + 1] - depth[face])) / f
    tx = (uv[face, 0, 0] + t * (uv[face, 3, 0] - uv[face, 0, 0])) * texture.shape[1] - 0.5
    ty = (1.0 - uv[face, :2, 1]) * texture.shape[0] - 0.5
    return pt, normals[face], zfac, tx, ty, v + 0.5 * (WIDTH - 1), mass


def fetch(tex, tx, ty):
    a = np.clip(tx, 0.0, tex.shape[1] - 1.0)
    b = np.clip(ty, 0.0, tex.shape[0] - 1.0)
    i, j = np.minimum(a.astype(int), tex.shape[1] - 2), np.minimum(b.astype(int), tex.shape[0] - 2)
    fx, fy = (a - i)[..., None], (b - j)[..., None]
    return (1.0 - fy) * ((1.0 - fx) * tex[j, i] + fx * tex[j, i + 1]) + fy * (
        (1.0 - fx) * tex[j + 1, i] + fx * tex[j + 1, i + 1]
    )


def integrate(front, decoder, degrees, order, vertical):
    """Use identical positions, visibility, pixel filter and weights for both colors."""
    xyz, _, _, tex = front
    pts, normals, zfac, tx, ty, pu, weights = samples(front, degrees, order)
    z0, z1 = xyz[0, :2, 2]
    pv = (np.arange(HEIGHT * vertical) + 0.5) / vertical - 0.5
    output = np.zeros((HEIGHT * WIDTH, 8), float)
    batch = max(1, 32768 // len(pv))
    count = 0
    for start in range(0, len(pts), batch):
        r = slice(start, start + batch)
        z = zfac[r, None] * (pv + 0.5 * (1.0 - HEIGHT))
        valid = (z >= z0) & (z <= z1)
        z = np.clip(z, z0, z1)
        pred = decoder(pts[r], normals[r], z)
        ty_2d = ty[r, 0, None] + (z - z0) / (z1 - z0) * (ty[r, 1, None] - ty[r, 0, None])
        truth = fetch(tex, tx[r, None], ty_2d)
        i, j = np.nonzero(valid)
        count += len(i)
        u, v = pu[r][i], pv[j]
        x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
        assert x0.min() >= 0 and x0.max() < WIDTH - 1 and y0.min() >= 0 and y0.max() < HEIGHT - 1
        cols = (*pred[i, j].T, *truth[i, j].T, np.abs(pred[i, j] - truth[i, j]).mean(1), 1.0)
        for x in (x0, x0 + 1):
            for y in (y0, y0 + 1):
                index = y * WIDTH + x
                weight = weights[r][i] / vertical * (1.0 - abs(u - x)) * (1.0 - abs(v - y))
                for ch, val in enumerate(cols):
                    output[:, ch] += np.bincount(index, weight * val, minlength=len(output))
    return output.reshape(HEIGHT, WIDTH, 8), count


def evaluate(front, decoder, views, n, angle, out, order, vertical):
    folder = views / f"x{angle:+03d}"
    with np.load(folder / "integrated.npz") as data, np.load(folder / "flat.npz") as plane:
        target = data["rgba"].astype(float)
        roi = mask(plane["rgba"][..., 3])
        A, B = plane["a"][roi].astype(float), plane["b"][roi].astype(float)
    image, count = integrate(front, decoder, angle, order, vertical)
    mass = image[..., 7:8]
    if np.min(mass[roi]) < 0.99 or not np.isfinite(image).all():
        raise ValueError("Invalid mesh reference coverage or colors")
    normalized = image[roi, :7] / mass[roi]
    pred = normalized[:, :3]
    tex = normalized[:, 3:6]
    ref = target[roi, :3] / target[roi, 3:4]

    def mix(rgb):
        return float(np.sum((rgb - A) * (B - A)) / np.square(B - A).sum())

    record = dict(
        nodes=n,
        angle=angle,
        order=order,
        vertical=vertical,
        quadrature_points=count,
        pixels=int(roi.sum()),
        min_mass=float(decoder.minimum),
        coverage=float(mass[roi].mean()),
        mesh_mix=mix(ref),
        texture_mix=mix(tex),
        texture_mae=float(np.abs(tex - ref).mean()),
        mix=mix(pred),
        mae=float(np.abs(pred - ref).mean()),
        paired_mae=float(np.abs(pred - tex).mean()),
        unfiltered_mae=float(normalized[:, 6].mean()),
    )
    # The normal settings must reconstruct the independent cached triangle image.
    if record["texture_mae"] > 0.002:
        raise ValueError(f"Check mesh, camera and quadrature against cached view: {record}")
    prefix = f"oracle-{n}-{angle}"
    rgba = np.concatenate((image[..., :3], mass), axis=2).astype(np.float32)
    exact = np.concatenate((image[..., 3:6], mass), axis=2).astype(np.float32)
    np.savez_compressed(out / f"{prefix}.npz", rgba=rgba, texture=exact)
    write_png(out / f"{prefix}.png", display(rgba))
    write_png(out / f"texture-{angle}.png", display(exact))
    return record


def check():
    """Validate slab projection and vectorized jets against unmodified bake definitions."""
    rng = np.random.default_rng(74185)
    for source_n, n in [(33, 17), (35, 9), (41, 11), (57, 17)]:
        fine = rng.normal(size=(source_n,) * 3).astype(np.float32)
        d = Decoder.__new__(Decoder)
        d.origin = np.array([-0.5, -0.43, -0.5])
        d.minimum = 1.0
        d.h = 1.0 / (n - 1)
        mid_n = min(source_n, 2 * n - 1)
        d.mid_h = 1.0 / (mid_n - 1)
        full = []
        for dim, h in ((n, d.h), (mid_n, d.mid_h)):
            dense = joint.project(fine, dim)
            vol, offset = front_slab(fine, dim, [-0.03, 0.035], d.origin[1], h)
            np.testing.assert_allclose(
                vol, dense[:, offset : offset + vol.shape[1]], atol=1.0e-7, rtol=1.0e-7
            )
            full.append((dense, vol, offset))
        d.coarse = full[0][1:]
        d.mid = full[1][1:]
        mat = rng.normal(0, 0.003, (n, n, n, 28)).astype("f")
        mat[..., 27] = 1.0
        d.coeff = mat[:, d.coarse[1] : d.coarse[1] + d.coarse[0].shape[1]]
        xy = rng.uniform([-0.45, -0.029], [0.45, 0.034], (13, 2))
        normal = rng.normal(size=(13, 3))
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        z = rng.uniform(-0.4, 0.4, (13, 51))
        pts = np.column_stack((np.repeat(xy, z.shape[1], 0), z.ravel())) - d.origin
        coarse = joint.evaluate(full[0][0], pts / d.h, d.h)
        intermediate = joint.evaluate(full[1][0], pts / d.mid_h, d.mid_h)
        short = np.column_stack((np.zeros(len(pts)), np.repeat(normal, z.shape[1], 0))) - intermediate
        long = intermediate - coarse
        short[:, 0] /= d.h
        long[:, 0] /= d.h
        vec = np.column_stack((np.ones(len(pts)), short, long))
        ids, basis = joint.corners(pts / d.h, np.array([n] * 3))
        coeffs = (mat.reshape(-1, 28)[ids] * basis.prod(2)[..., None]).sum(1)
        reference = expit(np.einsum("ij,ijk->ik", vec, coeffs[:, :27].reshape(-1, 9, 3)).clip(-20.0, 20.0))
        np.testing.assert_allclose(reference, d(xy, normal, z).reshape(-1, 3), atol=1.0e-11, rtol=1.0e-11)
    print("Self-check passed: cropped filter, both value-gradient jets and all RGB coefficients.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=["weak", "strong"], default="weak")
    p.add_argument("--levels", nargs="+", type=int)
    p.add_argument("--jsm", type=Path)
    p.add_argument("--fields", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--angles", type=int, nargs="+", default=[-45, 45])
    p.add_argument("--order", type=int, default=2)
    p.add_argument("--vertical", type=int, default=8)
    p.add_argument(
        "--check", action="store_true", help="Synthetic validation only, no cached geometry or writes."
    )
    args = p.parse_args()
    if args.check:
        check()
        return
    strong = args.case == "strong"
    levels = args.levels or ([117, 59] if strong else [233, 117, 59])
    assets = HERE.parent / "yarn-2" if strong else SCENE
    views = (assets if strong else HERE.parent) / "views"
    source = args.jsm or HERE / ("strong257.jsm" if strong else "input.jsm")
    fields = args.fields or HERE / ("strong257" if strong else "base")
    out = args.output or HERE / "oracle" / args.case
    if min(args.order, args.vertical) < 1 or any(abs(a) > 60 for a in args.angles):
        p.error("Use positive quadrature counts and angles between -60 and 60.")
    front = read_front(assets)
    y = front[0][..., 1]
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for n in levels:
        start = time.perf_counter()
        field = fields / f"Joint-{n}.gpis"
        print("Load", field.name, "from", fields, "with", source, flush=True)
        decoder = Decoder(field, source, n, (y.min(), y.max()))
        for angle in args.angles:
            record = evaluate(front, decoder, views, n, angle, out, args.order, args.vertical)
            record.update(case=args.case, jsm=str(source), field=str(field))
            print(json.dumps(record), flush=True)
            rows.append(record)
            (out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        del decoder
        print("Elapsed s", n, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
