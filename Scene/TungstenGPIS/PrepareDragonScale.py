"""Create and verify Dragon L0 variants with only the standard deviation reduced.

From the project root run python -B Scene/TungstenGPIS/PrepareDragonScale.py.
Requires NumPy and the Release blosc.dll, but no GPU or Falcor Python bindings.
"""
import argparse
import ctypes as ct
import hashlib
import json

import numpy as np

from CheckLOD import FILE, OBJECT, ROOT, SIZE, blosc, require


SOURCE = ROOT / "Scene/DragonGPIS/DragonGPIS.gpis"
OUT = ROOT / "build/TungstenGPIS/fixed-delta/fields"
DIVISORS = (16, 32, 64)


def decode(stream, dll, shape, dtype):
    n, = SIZE.unpack(stream.read(SIZE.size))
    a = np.empty(shape, dtype=dtype)
    require(16 <= n <= a.nbytes + 16, "Invalid frame size")
    packed = stream.read(n)
    decoded = ct.c_size_t()
    require(len(packed) == n and dll.blosc_cbuffer_validate(packed, n, ct.byref(decoded)) == 0
            and decoded.value == a.nbytes, "Bad Blosc frame")
    require(dll.blosc_decompress_ctx(packed, a.ctypes.data, a.nbytes, 1) == a.nbytes, "Blosc decode failed")
    return a


def encode_sigma(sigma, dll, *, threads=4):
    # Same compression settings as Bake.cpp.
    dll.blosc_compress_ctx.argtypes = (ct.c_int, ct.c_int, ct.c_size_t, ct.c_size_t, ct.c_void_p,
                                       ct.c_void_p, ct.c_size_t, ct.c_char_p, ct.c_size_t, ct.c_int)
    buf = ct.create_string_buffer(sigma.nbytes + 16)
    n = dll.blosc_compress_ctx(4, 1, sigma.itemsize, sigma.nbytes, sigma.ctypes.data,
                               buf, len(buf), b"lz4", 0, threads)
    require(n > 0, "Blosc encode failed")
    return SIZE.pack(n) + buf.raw[:n]


def prefix(stream, length, dest=None):
    """Copy or hash unchanged compressed mean slabs and the two file headers."""
    digest = hashlib.sha256()
    while length:
        chunk = stream.read(min(length, 4 << 20))
        require(chunk, "Truncated Dragon mean field")
        if dest is not None:
            dest.write(chunk)
        digest.update(chunk)
        length -= len(chunk)
    return digest.hexdigest()


def prepare(dll, verify_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open("rb") as f:
        magic, count, _ = FILE.unpack(f.read(FILE.size))
        require(magic == 0x31535047 and count == 1, "Expected the single-object Dragon field")
        header = OBJECT.unpack(f.read(OBJECT.size))
        x, y, z = header[:3]
        require(header[3:9] == (1, y, 1, x, 1, 1), "Expected Dragon's Y sigma and X length profiles")
        for _ in range(0, z, 8):
            n, = SIZE.unpack(f.read(SIZE.size))
            f.seek(n, 1)
        offset = f.tell()
        sigma = decode(f, dll, y, "<f4")
        after = f.tell()
        ell = decode(f, dll, x, "<f4")
        require(np.isfinite(sigma).all() and sigma.min() > 0 and (ell.min(), ell.max()) == header[13:15],
                "Invalid kernel data")
        f.seek(after)
        suffix = f.read()
        for divisor in DIVISORS:
            scaled = sigma / np.float32(divisor)
            path = OUT / f"Dragon-s{divisor}.gpis"
            reuse = verify_only or path.is_file()
            tmp = path if reuse else path.with_suffix(".part")
            f.seek(0)
            if reuse:
                digest = prefix(f, offset)
            else:
                with tmp.open("wb") as dst:
                    digest = prefix(f, offset, dst)
                    dst.write(encode_sigma(scaled, dll))
                    dst.write(suffix)
            with tmp.open("rb") as dst:
                require(prefix(dst, offset) == digest, "Header or mean changed")
                require(decode(dst, dll, y, "<f4").tobytes() == scaled.tobytes(), "Sigma changed during encoding")
                require(dst.read() == suffix, "Length profile or trailer changed")
            if not reuse:
                tmp.replace(path)
            print("Verified", path, flush=True)
    return header, sigma, ell, digest, hashlib.sha256(suffix).hexdigest()


def crossing_stats(dll, header, sigma, ell):
    """One center sample per sign-changing cell, including cells straddling two slabs."""
    nx, ny, nz = header[:3]
    dx = header[12]
    sigma_mid = .5 * (sigma[1:] + sigma[:-1])
    ell_mid = .5 * (ell[1:] + ell[:-1])
    values = []
    with SOURCE.open("rb") as f:
        f.seek(FILE.size + OBJECT.size)
        prev = None
        for start in range(0, nz, 8):
            m = decode(f, dll, (min(8, nz - start), ny, nx), "<f2")
            if prev is not None:
                m = np.concatenate((prev, m))
            prev = m[-1:].copy()
            # Comparing the FP16 sign bit avoids converting the whole grid.
            signs = (m.view("<u2") & 0x8000) != 0
            first = signs[:-1, :-1, :-1]
            active = np.zeros_like(first)
            for j in range(1, 8):
                z, y, x = j >> 2, (j >> 1) & 1, j & 1
                active |= signs[z:z+len(first), y:y+ny-1, x:x+nx-1] != first
            iz, iy, ix = np.nonzero(active)
            if not ix.size:
                continue
            corners = np.array([m[iz+(j >> 2), iy+((j >> 1) & 1), ix+(j & 1)]
                                for j in range(8)], np.float32).reshape(2, 2, 2, -1)
            # At the center each partial is the mean of the four parallel edges.
            differences = [np.diff(corners, axis=a).reshape(4, -1).mean(axis=0) for a in range(3)]
            g = np.linalg.norm(differences, axis=0)
            keep = corners.min(axis=(0, 1, 2)) < 0
            require(np.all(g[keep] > 0), "Undefined linearized thickness at a zero-gradient crossing")
            # g is the gradient norm in voxel coordinates, equal to h * |grad mu|.
            g = g[keep]
            s = sigma_mid[iy[keep]]
            length = ell_mid[ix[keep]]
            values.append(np.array([g, s / g, s * dx / (g * length)]))
    return {
        "crossing_cells": sum(a.shape[1] for a in values),
        "gradient_norm": quantiles(np.concatenate([a[0] for a in values]) / dx),
        "normal_stddev_over_h": quantiles(np.concatenate([a[1] for a in values])),
        "normal_stddev_over_ell": quantiles(np.concatenate([a[2] for a in values])),
    }


def quantiles(values):
    levels = [5, 25, 50, 75, 95]
    return {f"p{q}": float(v) for q, v in zip(levels, np.percentile(values, levels))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check existing variants and refresh stats.json")
    args = parser.parse_args()
    dll = blosc()
    h, sigma, ell, digest, suffix = prepare(dll, args.verify_only)
    stats = {
        "source": SOURCE.relative_to(ROOT).as_posix(), "mean_nodes_xyz": h[:3], "voxel_width": h[12],
        "sigma_y_range": [float(sigma.min()), float(sigma.max())], "ell_x_range": h[13:15],
        "verification": {
            "header_and_compressed_mean_sha256": digest, "ell_and_trailer_sha256": suffix,
            "sigma": "Decoded float32 bytes exactly equal source sigma divided by the respective power of two.",
        },
        "method": [
            "Scan all L0 cells, including boundaries between successive eight-plane slabs.",
            "Select cells with differing FP16 corner sign bits and at least one strictly negative mean.",
            "Use equal weight per selected cell and linear percentiles. Evaluate sigma, ell and the trilinear mean gradient at each cell center.",
            "Approximate normal displacement standard deviation by sigma / ||grad mu||, using a first-order linearization. This is not an observed first-hit statistic.",
            "For a positive constant amplitude multiplier both normalized displacement quantiles scale by the same factor.",
        ],
        **crossing_stats(dll, h, sigma, ell),
    }
    stats["variants"] = {
        f"Dragon-s{d}.gpis": {
            "sigma_multiplier": 1 / d,
            **{k: {p: v / d for p, v in stats[k].items()}
               for k in ("normal_stddev_over_h", "normal_stddev_over_ell")},
        } for d in DIVISORS
    }
    path = OUT / "stats.json"
    path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Wrote", path)


if __name__ == "__main__":
    main()
