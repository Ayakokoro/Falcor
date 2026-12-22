"""Check JGP1 pairs and quantify the surface shape learned at the front of the cloth.
The central XZ window and Y axis are diagnostics only. They are never fed to the solver.
"""

import argparse
import ctypes as ct
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import JointGPIS as j

ROOT = Path(__file__).resolve().parents[2] / "build" / "LenticularWeave" / "GenericProbe"


def read(path):
    dll = ct.CDLL(str(j.BIN / "blosc.dll"))
    dll.blosc_decompress_ctx.argtypes = (ct.c_char_p, ct.c_void_p, ct.c_size_t, ct.c_int)
    with path.open("rb") as stream:
        head = j.FILE.unpack(stream.read(j.FILE.size))
        assert head[:2] == (b"JGP1", 1)
        hdr = j.OBJECT.unpack(stream.read(j.OBJECT.size))
        count, band, bg, low0, low1 = j.JOINT.unpack(stream.read(j.JOINT.size))
        shape = np.array(hdr[:3])
        vox = (shape + 3) // 4

        def frames(n, k, dtype):
            arr = np.empty((n, k), dtype=dtype)
            for start in range(0, n, j.CHUNK):
                dst = arr[start : start + j.CHUNK]
                (size,) = struct.unpack("<I", stream.read(4))
                data = stream.read(size)
                if dll.blosc_decompress_ctx(data, dst.ctypes.data, dst.nbytes, 1) != dst.nbytes:
                    raise ValueError(f"Corrupt JGP1 frame in {path}")
            return arr

        pages = frames(vox.prod(), 5, "<u4")
        geo = frames(count, 16, "<f4")
        mat = frames(count, 36, "<f2")
        assert not stream.read(1)
    return hdr, pages, geo, mat


def measure(path, control):
    hdr, pages, g, m = read(path)
    if control:
        hdr0, p0, g0, m0 = read(control)
        assert hdr == hdr0
        np.testing.assert_array_equal(pages, p0)
        np.testing.assert_array_equal(g, g0)
        np.testing.assert_array_equal(m[:, :3], m0[:, :3])
        assert not m0[:, 6:30].any() and m[:, 6:30].any()
    # Subset of vertical grid lines well inside the silhouette.
    dims = np.asarray(hdr[:3])
    h = hdr[12]
    origin = np.asarray(hdr[9:12])
    blocks = (dims + 3) // 4
    words = pages[:, 1:3].copy().view("<u8").reshape(-1)
    page, idx = np.nonzero((words[:, None] >> np.arange(64, dtype=np.uint64)) & 1)
    np.testing.assert_array_equal(np.searchsorted(page, np.arange(len(words))), pages[:, 0])
    ix = np.column_stack(np.unravel_index(page, blocks[::-1]))[:, ::-1] * 4
    ix += np.column_stack(np.unravel_index(idx, (4, 4, 4)))[:, ::-1]
    assert (ix < dims).all() and len(ix) == len(g)
    point = origin + ix * h
    inside = (abs(point[:, 0]) < 0.90) & (abs(point[:, 2]) < 0.55)
    cols = ix[inside, 2] * dims[0] + ix[inside, 0]
    ids, ic = np.unique(cols, return_inverse=True)
    number = len(ids)
    # Minimum of the stored mean and signed distance in sigma units.
    mu = g[inside, 0]
    z = mu / g[inside, 1]
    min_mu = np.full(number, np.inf)
    min_z = min_mu.copy()
    np.minimum.at(min_mu, ic, mu)
    np.minimum.at(min_z, ic, z)
    front = inside & (abs(point[:, 1]) < 0.51 * h)
    assert front.any()
    # Gradient variance of the locally frozen kernels along the transverse axis.
    a = g[front, 1] * np.cos(g[front, 2])
    b = g[front, 1] * np.sin(g[front, 2])
    q1, q2 = g[front, 4], g[front, 8]
    srms = np.sqrt(a * a * q1 + b * b * q2)
    rates = np.linalg.norm(m[front, 6:30].astype(float).reshape((-1, 8, 3)), axis=2)
    return dict(
        field=str(path.name),
        h=h,
        checked_pair=bool(control),
        lines=number,
        negative_fraction=float((min_mu < 0).mean()),
        min_mean_median=float(np.median(min_mu)),
        min_z_median=float(np.median(min_z)),
        sigma_median=float(np.median(g[front, 1])),
        slope_rms_x_median=float(np.median(srms)),
        median_ell_x=[float(np.median(1 / np.sqrt(q))) for q in (q1, q2)],
        median_regression_norm=np.median(rates, axis=0).tolist(),
    )


def pair_samples(root):
    """Keep the exact same clipped samples for both fine SDF resolutions."""

    low = root / "weak257.jsm"
    high = root / "input.jsm"
    out = root / "matched257.jsm"
    o1, h1, m1, _ = j.observations(low)
    o2, h2, m2, points = j.observations(high)
    np.testing.assert_allclose(o1, o2, atol=1.0e-6)
    np.testing.assert_allclose((len(m1) - 1) * h1, (len(m2) - 1) * h2, rtol=1.0e-6)
    with low.open("rb") as a, high.open("rb") as b, out.open("wb") as w:
        w.write(a.read(j.JSM.size + m1.nbytes))
        b.seek(j.JSM.size + m2.nbytes)
        shutil.copyfileobj(b, w, length=2**20)
    _, _, sdf, paired = j.observations(out)
    assert np.array_equal(sdf, m1)
    assert points.shape == paired.shape
    for i in range(0, len(paired), 131072):
        np.testing.assert_array_equal(points[i : i + 131072], paired[i : i + 131072])
    print(len(paired), "same clipped colour and geometry observations, two different SDF resolutions")


def diagnose_sdf(root):
    rows = []

    for name in ("input", "weak257", "strong257"):
        path = root / (name + ".jsm")
        if not path.is_file():
            continue
        origin, h, grid, samples = j.observations(path)
        n = len(grid)
        x = origin[0] + np.arange(n) * h
        interior = np.abs(x) < 0.9
        line = grid[n // 2, :, interior].T
        assert line.shape == (n, int(interior.sum()))
        assert np.all(line[-1] > 0) and np.all((line < 0).any(0))
        k = n - 1 - np.argmax((line < 0)[::-1, :], axis=0)
        idx = np.arange(line.shape[1])
        a, b = line[k, idx], line[k + 1, idx]
        surface = origin[1] + h * (k + a / (a - b))
        meta = dict(
            name=name,
            n=n,
            spacing=float(h),
            surface_samples=len(samples),
            central_columns=len(idx),
            min_y=float(surface.min()),
            max_y=float(surface.max()),
            std_y=float(surface.std()),
        )
        print(meta)
        rows.append(meta)
    (root / "sampling.json").write_text(json.dumps(rows, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--pair-samples",
        action="store_true",
        help="Use the weak 465-cube surface observations with the 257-cube SDF and exit.",
    )
    args = parser.parse_args()
    if args.pair_samples:
        pair_samples(args.root)
        return
    diagnose_sdf(args.root)
    rows = []
    for folder, matched in [
        ("base", "independent"),
        ("strong257", "strong-independent"),
        ("weak257", None),
        ("strong-aware", None),
        ("aware", None),
    ]:
        path = args.root / folder
        for src in sorted(path.glob("Joint-*.gpis")):
            if folder == "aware" and src.name not in ["Joint-201.gpis", "Joint-101.gpis", "Joint-51.gpis"]:
                continue
            if folder not in ("aware", "strong-aware") and src.stem.count("-") != 1:
                continue
            control = args.root / matched / src.name if matched else None
            if matched and not control.exists():
                continue
            row = measure(src, control)
            row.update(group=folder)
            rows.append(row)
            print(
                folder,
                src.name,
                "negative",
                round(row["negative_fraction"], 3),
                "min/sigma",
                round(row["min_z_median"], 2),
                "slope",
                round(row["slope_rms_x_median"], 4),
                "lengths",
                np.round(row["median_ell_x"], 6),
                flush=True,
            )
    (args.root / "diagnostic.json").write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
