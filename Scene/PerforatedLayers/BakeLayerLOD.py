"""Bake both plates as one field, always starting from the original grid."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from ValidateLayerCorrelation import PROBES, VIEWS, OUT as BASE, fields, write_field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"TungstenGPIS"))
from BakeLOD import BUILD, OUT as BAKERS, compile_baker, projection_control
from CheckLOD import FILE, OBJECT, SIZE, blosc, check_fields

OUT = BASE / "lod"
METHODS = ("project", "point", "variance", "gradient", "acf")
LEVELS = (1, 2, 3, 4)


def cases():
    yield 0, "source", "L0"
    for level in LEVELS:
        for method in METHODS:
            yield level, method, f"L{level}-{method}"


def read_grid(fp, shape, dtype, lib):
    grid = np.empty(shape[::-1], dtype=dtype)
    for start in range(0, len(grid), 8):
        slab = grid[start:start+8]
        n, = SIZE.unpack(fp.read(SIZE.size))
        data = fp.read(n)
        if len(data) != n or lib.blosc_decompress_ctx(data, slab.ctypes.data, slab.nbytes, 1) != slab.nbytes:
            raise ValueError("Invalid GPIS slab")
    return grid


def back_control(folder, tag, lib):
    """Keep the joint bake's domain, kernel and entire rear half for a marginal test."""
    with (folder/(tag+".gpis")).open("rb") as fp:
        header = fp.read(FILE.size + OBJECT.size)
        h = OBJECT.unpack(header[FILE.size:])
        mu = read_grid(fp, h[:3], "<f2", lib)
        pos = fp.tell()
        sigma = read_grid(fp, h[3:6], "<f4", lib)
        ell = read_grid(fp, h[6:9], "<f4", lib)
        fp.seek(pos)
        tail = fp.read()
    # Use a coarse node near the midpoint in the air gap. Beyond it, increase
    # the mean toward the camera. Never refit the kernel on an isolated plate.
    cells = (len(mu)-1 if tag=="L0" else float(np.frombuffer(tail[-4:], dtype="<f4")[0]))
    k = round(.5*cells)
    sigma = np.broadcast_to(sigma, mu.shape)
    ell = np.broadcast_to(ell, mu.shape)
    # The standardized mean must really be a 1D profile for the single-point
    # transmission bound. Never use a minimum outside the clipped domain.
    u = mu/sigma
    if np.any(np.ptp(u, axis=(1,2))) or np.argmin(u[:, 0, 0]) > cells:
        raise ValueError("Invalid profile for the transmission bound")
    air = float(np.min(mu[k]/sigma[k]))
    if air < 5.:
        raise ValueError(f"Cannot separate lobes at {folder}/{tag} ({air:.2f} sigma)")
    info = dict(air_sigma=air, front_min=float((mu[k:]/sigma[k:]).min()),
                back_min=float((mu[:k+1]/sigma[:k+1]).min()),
                ell_min=float(ell.min()), ell_max=float(ell.max()))
    mu[k+1:] = max(float(mu.max()), 12.*float(sigma.max()))
    with (folder/(tag+"-back.gpis")).open("wb") as fp:
        fp.write(header)
        for i in range(0, len(mu), 8):
            slab = mu[i:i+8]
            n = slab.nbytes
            fp.write(SIZE.pack(n+16))
            fp.write(bytes([2, 1, 2, 2]))
            fp.write(SIZE.pack(n)*2 + SIZE.pack(n+16))
            fp.write(slab.tobytes())
        fp.write(tail)
    return info


def bake():
    BAKERS.mkdir(exist_ok=True, parents=True)
    exe = BAKERS/"BakeLOD.exe"
    if not exe.exists() or any((Path(__file__).resolve().parents[1]/"TungstenGPIS"/p).stat().st_mtime_ns
                               > exe.stat().st_mtime_ns for p in ("BakeLOD.cpp", "LODGrid.h")):
        exe = compile_baker(BAKERS, "BakeLOD.cpp", "BakeLOD.exe")
    lib = blosc()
    env = os.environ.copy()
    env["PATH"] = str(BUILD/"bin/Release") + os.pathsep + env["PATH"]
    for case in (*PROBES, *VIEWS):
        name, sigma, ell, gap = case
        probe = case in PROBES
        dest = OUT/name
        dest.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            folder = Path(scratch)
            src = folder/"L0.gpis"
            origin, grids = fields(probe, name=="original", gap)
            write_field(src, origin, grids["both"], sigma, ell)
            subprocess.run([exe, src, folder, *map(str, LEVELS)], check=True, env=env)
            for level in LEVELS:
                projection_control(folder, level)
            check_fields(name, src, folder, LEVELS, lib)
            if probe:
                profiles = {tag: back_control(folder, tag, lib) for _, _, tag in cases()}
                (folder/"profiles.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")
            for asset in folder.iterdir():
                asset.replace(dest/asset.name)


if __name__ == "__main__":
    bake()
