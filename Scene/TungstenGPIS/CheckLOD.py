"""Stream and validate Tungsten GPIS LODs and report raw texture storage."""

import argparse
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCENES = ("ChessSet", "DragonGPIS")
CHANNELS = ("mean", "sigma", "ell")
METHODS = ("point", "variance", "gradient", "acf", "project")
FILE = struct.Struct("<IIf")
OBJECT = struct.Struct("<9I11fI")
SIZE = struct.Struct("<I")


def blosc():
    lib = ct.CDLL(str(ROOT / "build/windows-vs2022/bin/Release/blosc.dll"))
    lib.blosc_cbuffer_validate.argtypes = (ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_size_t))
    lib.blosc_decompress_ctx.argtypes = (ct.c_char_p, ct.c_void_p, ct.c_size_t, ct.c_int)
    return lib


def require(ok, message):
    if not ok:
        raise ValueError(message)


def coarse_size(size, factor):
    return [(n - 1 + factor - 1) // factor + 1 for n in size]


def grid(stream, lib, channel, size, levels):
    """Hash decoded values in ZYX order, independent of compressed slab boundaries."""
    x, y, z = size
    dtype = np.dtype("<f2" if channel == "mean" else "<f4")
    digest = hashlib.sha256()
    # Build every point-sampled reference in one L0 pass, including clamped end planes.
    refs = {}
    for level in levels:
        factor = 1 << level
        axes = [np.minimum(np.arange(k) * factor, n - 1)
                for k, n in zip(coarse_size(size, factor), size)]
        refs[level] = (hashlib.sha256(), *axes)

    lo, hi = math.inf, -math.inf
    for start in range(0, z, 8):
        depth = min(z - start, 8)
        expected = x * y * depth * dtype.itemsize
        packed, = SIZE.unpack(stream.read(SIZE.size))
        require(16 <= packed <= expected + 16, f"{channel} invalid compressed size at z={start}")
        data = stream.read(packed)
        decoded = ct.c_size_t()
        require(len(data) == packed and lib.blosc_cbuffer_validate(data, packed, ct.byref(decoded)) == 0
                and decoded.value == expected, f"{channel} invalid Blosc frame at z={start}")
        slab = np.empty((depth, y, x), dtype=dtype)
        require(lib.blosc_decompress_ctx(data, slab.ctypes.data, expected, 4) == expected,
                f"{channel} decompression failed at z={start}")
        digest.update(slab)
        for result, ix, iy, iz in refs.values():
            local = iz[(iz >= start) & (iz < start + depth)] - start
            if local.size:
                result.update(slab[np.ix_(local, iy, ix)])
        for plane in slab:
            values = plane.astype(np.float32, copy=False)
            a, b = float(values.min()), float(values.max())
            require(math.isfinite(a) and math.isfinite(b), f"{channel} non-finite value near z={start}")
            lo, hi = min(a, lo), max(b, hi)
    require(channel != "sigma" or lo >= 0, "negative sigma")
    require(channel != "ell" or lo > 0, "non-positive ell")
    return [lo, hi], digest.digest(), {level: ref[0].digest() for level, ref in refs.items()}


def inspect(path, lib, level, method, source=None, levels=()):
    result = dict(level=level, method=method, file=path.name, file_bytes=path.stat().st_size,
                  grid_bytes=dict.fromkeys(CHANNELS, 0), objects=[])
    hashes = {}
    with path.open("rb") as stream:
        magic, count, ground = FILE.unpack(stream.read(FILE.size))
        require(magic == 0x31535047 and count in (1, 2) and math.isfinite(ground), "invalid GPS1 header")
        result["ground_y"] = ground
        if source:
            require(count == len(source["objects"]) and ground == source["ground_y"], "scene header changed")
        for i in range(count):
            h = OBJECT.unpack(stream.read(OBJECT.size))
            sizes = {key: list(h[3*k:3*k+3]) for k, key in enumerate(CHANNELS)}
            origin, spacing, bounds = h[9:12], h[12], h[13:15]
            material = dict(color=h[15:18], roughness=h[18], metallic=h[19], id=h[20])
            require(all(map(math.isfinite, h[9:20])) and spacing > 0 and 0 < bounds[0] <= bounds[1]
                    and all(0 <= x <= 1 for x in h[15:20]) and h[20] <= 3, f"object {i} invalid parameters")
            require(all(n >= 2 for n in sizes["mean"]), f"object {i} invalid dimensions")
            if source:
                original = source["objects"][i]
                factor = 1 << level
                require(origin == original["origin"] and material == original["material"],
                        f"object {i} origin or material changed")
                require(spacing == factor * original["voxel_width"], f"object {i} incorrect spacing")
                point = {k: coarse_size(v, factor) for k, v in original["size"].items()}
                for key, shape in sizes.items():
                    expected = [point["mean"]]
                    if method in ("point", "project"):
                        expected = [point[key]]
                    elif method == "variance" and key == "ell":
                        expected = [point[key]]
                    require(shape in expected, f"object {i} {key} size {shape}, expected {expected}")
            ranges = {}
            for key, shape in sizes.items():
                require(all(k in (1, n) for k, n in zip(shape, sizes["mean"])),
                        f"object {i} invalid {key} broadcast axes")
                result["grid_bytes"][key] += math.prod(shape) * (2 if key == "mean" else 4)
                ranges[key], digest, refs = grid(stream, lib, key, shape, levels)
                hashes[level, i, key] = digest
                for lod, value in refs.items():
                    hashes[lod, i, key] = value
            require(bounds[0] <= ranges["ell"][0] and bounds[1] >= ranges["ell"][1],
                    f"object {i} ell exceeds declared bounds {bounds}")
            result["objects"].append(dict(size=sizes, origin=origin, voxel_width=spacing,
                                          ell_bounds=bounds, material=material, ranges=ranges))
        if source:
            require(stream.read(4) == b"CLIP", "missing LOD bounds")
            for original, obj in zip(source["objects"], result["objects"]):
                cells = struct.unpack("<3f", stream.read(12))
                require(list(cells) == [(n - 1) / (1 << level) for n in original["size"]["mean"]],
                        "changed world bounds")
                obj["valid_cells"] = cells
        require(not stream.read(1), "trailing data")
    result["texture_bytes"] = sum(result["grid_bytes"].values())
    return result, hashes


def check_fields(scene, src, folder, levels, lib):
    source, points = inspect(src, lib, 0, "source", levels=levels)
    assets = [source]
    for level in levels:
        for method in METHODS:
            path = folder / f"L{level}-{method}.gpis"
            print(f"Checking {scene}/{path.name}", flush=True)
            asset, hashes = inspect(path, lib, level, method, source)
            if method == "variance":
                filtered = hashes
            for key, digest in hashes.items():
                if method == "point" or (method == "project" and key[2] != "mean") or (method == "variance" and key[2] == "ell"):
                    require(points[key] == digest, f"{path.name} {key} differs from sampled L0")
                elif key[2] != "ell":
                    require(filtered[key] == digest, f"{path.name} {key} differs from variance")
            assets.append(asset)
    report = json.dumps(dict(scene=scene, assets=assets), indent=2, allow_nan=False)
    target = folder / "storage.json"
    target.write_text(report + "\n", encoding="utf-8")
    print(f"Validated {len(assets)} assets and wrote {target}")


def check(scene, levels, lib):
    folder = ROOT / "build/TungstenGPIS/lod" / scene
    src = ROOT / "Scene" / scene / f"{scene}.gpis"
    check_fields(scene, src, folder, levels, lib)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", choices=SCENES, action="extend")
    parser.add_argument("--levels", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    args = parser.parse_args()
    lib = blosc()
    for name in args.scene or SCENES:
        check(name, sorted(set(args.levels)), lib)
