"""Fit the open checkerboards with the existing multiview, finite-lattice visibility fitter."""
import argparse
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys

import numpy as np

from Generate import BOARDS, SWATCHES, panels


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build/Checkerboards/gpis"
RELEASE = ROOT / "build/windows-vs2022/bin/Release"
# Align the PT receiver with the LatticeGPIS pass's axis-aligned square.
EDGE = np.hypot(1.844, 1.222)
C, S = 1.844 / EDGE, 1.222 / EDGE
ROTATION = np.array([[C, 0, S], [0, 1, 0], [-S, 0, C]])
srgb = np.array(SWATCHES) / 255.
COLORS = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055)**2.4)


def splat(quads, origin, h, n):
    """Deposit open surface area (units h^2) onto nodes by trilinear weights."""
    area = np.zeros((2, n, n, n))
    totals = np.zeros(2)
    for k, quad in quads:
        a, b, _, d = (quad - origin) / h
        du, dv = b-a, d-a
        nu, nv = np.ceil(12*np.linalg.norm([du, dv], axis=1)).astype(int)
        u, v = np.meshgrid((np.arange(nu)+.5)/nu, (np.arange(nv)+.5)/nv)
        p = a + u.ravel()[:, None]*du + v.ravel()[:, None]*dv
        mass = np.linalg.norm(np.cross(du, dv))
        totals[k] += mass
        cell = np.floor(p).astype(int)
        f = p-cell
        for offset in np.ndindex(2, 2, 2):
            w = np.prod(np.where(offset, f, 1.-f), axis=1)
            x, y, z = (cell+offset).T
            np.add.at(area[k], (z, y, x), w * mass / len(p))
    np.testing.assert_allclose(area.sum((1, 2, 3)), totals, rtol=1e-7)
    return area


def prior(area, h):
    from scipy.special import ndtr
    # FoliageGPISBake: a two-sided sheet has mean projected area A/2.
    # Invert phi(u)/Phi(u) = sqrt(2 pi) ell * rate, with u = mu/sigma.
    target = np.sqrt(2*np.pi) * .32 * .5 * area.sum(0)
    lo, hi = np.full_like(target, -6.), np.full_like(target, 6.)
    for _ in range(26):
        mid = (lo+hi)*.5
        below = np.exp(-mid**2/2) / (np.sqrt(2*np.pi)*ndtr(mid)) > target
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    u = .5*(lo+hi)
    sigma = np.where(u < 4, .24*h, 0.)
    mu = np.where(sigma > 0, sigma*u, h)
    # Freeze the same area-weighted surface material in both experiments.
    cells = sum(area[:, z:z+len(u)-1, y:y+len(u)-1, x:x+len(u)-1]
                for z, y, x in np.ndindex(2, 2, 2))
    total = cells.sum(0)
    red = np.divide(cells[0], total, out=np.zeros_like(total), where=total>0)
    albedo = COLORS[1] + red[..., None]*(COLORS[0]-COLORS[1])
    return mu, sigma, albedo


def hits(p, d, h, boards=BOARDS, parity=(0, 0)):
    """Exact ray / occupied cell tests for the two generated checker planes."""
    flags = np.zeros((len(p), 2), dtype=bool)
    for k, (_, count, center, side, normal) in enumerate(boards):
        nx, _, nz = normal
        denom = d @ normal
        s = np.divide((center-p) @ normal, denom, out=np.full(len(p), 1.e6), where=denom != 0)
        q = p + s[:, None]*d
        a = (q-center) @ [nz, 0, -nx] / (nx*nx+nz*nz)
        i = np.floor((a/side + .5)*count)
        j = np.floor((q[:, 1]-center[1])*count/side)
        tile = ((q[:, 1] >= 0) & (i >= 0) & (j >= 0) & (i < count) &
                (j < count) & ((i+j) % 2 == parity[k]) & (np.abs(s) <= 4*h))
        flags[:, 0] |= tile & (s < 0)
        flags[:, 1] |= tile & (s >= 0)
    return flags


def prepare(work, size, rays, boards=BOARDS, parity=(0, 0)):
    quads = [(k, np.asarray(q) @ ROTATION.T) for k, q in panels(boards, parity)]
    points = np.concatenate([q for _, q in quads])
    h = np.ptp(points, axis=0).max()/size
    n = size+7  # Three guard cells on each side, plus one endpoint.
    origin = (points.min(0)+points.max(0)-(n-1)*h)*.5
    area = splat(quads, origin, h, n)
    mu, sigma, albedo = prior(area, h)
    base = work / "base"
    base.mkdir(parents=True, exist_ok=True)
    for name, data in (("mean", mu), ("sigma", sigma), ("ell", np.full_like(mu, .32*h)), ("albedo", albedo)):
        data.astype("<f4").tofile(base/(name+".f32"))
    nodes = np.argwhere(sigma > 0)[:, ::-1]
    info = dict(shape=list(mu.shape), origin=origin.tolist(), voxel_size=h, min_ell=.32*h,
                spacing=.16*h, resolution=size, rotation=ROTATION.tolist(), active=len(nodes))
    (base/"field.json").write_text(json.dumps(info, indent=2))
    rng = np.random.default_rng(51257)
    with (work/"chords.f32").open("wb") as file:
        for start in range(0, len(nodes), 512):
            xyz = np.repeat(nodes[start:start+512], rays, axis=0)
            p = (xyz + rng.uniform(-.5, .5, xyz.shape)).astype("<f4")
            d = rng.normal(size=p.shape)
            d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype("<f4")
            labels = hits((origin+p*h) @ ROTATION, d @ ROTATION, h, boards, parity)
            np.column_stack((p, d, labels)).astype("<f4").tofile(file)
    print(f"{size} cells, {len(nodes)} active nodes, {len(nodes)*rays} chords", flush=True)


def publish(work, variants=("prior", "fit", "refined")):
    OUT.mkdir(parents=True, exist_ok=True)
    tool = OUT/"WriteField.exe"
    source = HERE/"WriteField.cpp"
    if not tool.exists() or tool.stat().st_mtime < source.stat().st_mtime:
        compile_baker = run_path(str(ROOT/"Scene/TungstenGPIS/Bake.py"))["compile_baker"]
        compile_baker(OUT, source, tool.name)
    base = work/"base"
    info = json.loads((base/"field.json").read_text())
    env = dict(os.environ, PATH=str(RELEASE)+os.pathsep+os.environ["PATH"])
    for name in variants:
        folder = {"prior": base, "fit": work/"fit/fitted"}.get(name, work/name)
        if (folder/"phase.f32").exists() != (name == "signed"):
            raise ValueError(f"Expected phase.f32 only for the signed field in {folder}")
        if folder != base:
            (folder/"albedo.f32").write_bytes((base/"albedo.f32").read_bytes())
        subprocess.run([tool, folder, work/(name+".vdb"), str(info["shape"][0]), str(info["voxel_size"]),
                        *map(str, info["origin"])], env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, nargs="+", default=[16, 64])
    p.add_argument("--stage", choices=["all", "prepare", "fit", "publish"], default="all")
    p.add_argument("--variant", nargs="+", choices=["prior", "fit", "refined", "joint", "signed"],
                   default=["prior", "fit", "refined"], help="Fields to pack. Train joint/signed with FitJoint.py first.")
    args = p.parse_args()
    for size in args.size:
        if size < 8:
            p.error("Use at least 8 cells across the scene.")
        work = OUT/str(size)
        if args.stage in ("all", "prepare"):
            prepare(work, size, 192 if size <= 16 else 48)
        if args.stage in ("all", "fit"):
            subprocess.run([sys.executable, "-B", HERE.parent/"isBayCedar/FitVisibility.py",
                            "--work", work, "--output", work/"fit", "--epochs", "6", "--steps", "256",
                            "--batch", "512" if size <= 16 else "2048"], check=True)
            subprocess.run([sys.executable, "-B", HERE/"RefineGPIS.py", "--size", str(size)], check=True)
        if args.stage in ("all", "publish"):
            publish(work, args.variant)


if __name__ == "__main__":
    main()
