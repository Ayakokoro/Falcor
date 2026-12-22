"""Cross-check generated geometry, JGP1 slabs, captures and the offline report."""

import base64
import ctypes as ct
import gzip
import json
import struct
import sys
import numpy as np

from Benchmark import LEVELS, MODES, read
from Design import ANGLES, THICK, N, OUT, DIR, CHANNELS, SEED, SIDE, coefficients, evaluate
from Screen import check, unpack
from Volume import joint, initial


def read_grid(path):
    dll = ct.CDLL(str(joint.BIN / ("blosc.dll" if sys.platform == "win32" else "libblosc.so")))
    dll.blosc_decompress_ctx.argtypes = ct.c_char_p, ct.c_void_p, ct.c_size_t, ct.c_int
    with path.open("rb") as f:

        def record(fmt):
            return fmt.unpack(f.read(fmt.size))

        def frames(rows, cols, dtype):
            a = np.empty((rows, cols), dtype)
            for start in range(0, len(a), joint.CHUNK):
                dest = a[start : start + joint.CHUNK]
                (size,) = struct.unpack("<I", f.read(4))
                blob = f.read(size)
                code = dll.blosc_decompress_ctx(blob, dest.ctypes.data, dest.nbytes, 1)
                assert code == dest.nbytes
            return a

        tag, count, _ = record(joint.FILE)
        desc = record(joint.OBJECT)
        nodes, *_ = record(joint.JOINT)
        assert tag == b"JGP1" and count == 1 and desc[:9] == desc[:3] * 3
        nx, ny, nz = desc[:3]
        h = 1.0 / (nx - 1)
        assert nx == ny and nx * nz * ny == nodes
        np.testing.assert_allclose(desc[9:13], [-0.5, -0.5, -0.5 * (nz - 1) * h, h])
        shape = (nz, ny, nx)
        active = np.ones(shape, bool)
        pages, order = joint.directory(active, ~active)
        np.testing.assert_array_equal(frames(len(pages), 5, np.uint32), pages)
        g = np.empty((nodes, 16), "f")
        g[order] = frames(nodes, 16, "f")
        rgb = frames(nodes, 36, np.float16)
        assert not f.read(1)
        assert np.all(g[:, 1] == np.float32(1.0 / N))
        assert np.all(g[:, 4:7] > 0.0) and np.all(g[:, 8:11] > 0.0)
        assert not g[:, [7, 11, 12, 13, 14, 15]].any()
        assert np.max(abs(rgb[:, :3] - CHANNELS)) < 0.0005
        return np.column_stack((N * g[:, 0], g[:, 2], g[:, 4:7] / (N * N), g[:, 8:11] / (N * N))).reshape(
            *shape, 8
        )


def check_slabs():
    keys = ["design", "matched"] + [f"{method}-{level}" for level in LEVELS[1:] for method in MODES]
    for key in keys:
        whole = read_grid(DIR / f"{key}-d8.gpis")
        if key in ("design", "matched"):
            grid = initial("dual" if key == "design" else "single", 8)
        else:
            grid = np.load(OUT / f"{key}.npy")
            if key.endswith("-0"):
                grid = np.broadcast_to(grid[0, 0, 0], whole.shape)
        np.testing.assert_allclose(whole, grid, rtol=2.0e-6, atol=1.0e-8)
        for t in THICK:
            part = read_grid(DIR / f"{key}-d{t}.gpis")
            np.testing.assert_array_equal(part, whole[-(1 + (len(whole) - 1) * t // 8) :])
    a = read_grid(DIR / "design-d8.gpis")
    b = read_grid(DIR / "matched-d8.gpis")
    w = np.sin(a[..., 1:2]) ** 2
    np.testing.assert_allclose(a[..., 2:5] * (1 - w) + a[..., 5:] * w, b[..., 2:5], rtol=2.0e-6)
    print("PASS", len(keys) * len(THICK), "JGP1 files, equal Hessian and exact crop check")


def geometry():
    check()
    params = coefficients(SEED)
    np.testing.assert_array_equal(params, np.load(OUT / "waves.npy"))
    raw = np.load(OUT / "raw.npy", mmap_mode="r")
    idx = np.random.default_rng(3117).integers(N, size=(200, 3))
    np.testing.assert_allclose(
        evaluate((idx[:, ::-1] + 0.5) / N - 0.5, params), raw[tuple(idx.T)], atol=2.0e-6
    )
    solid = unpack()
    stats = json.loads((OUT / "screen.json").read_text())
    assert stats["solid"]["components"] == stats["void"]["components"] == 1
    assert all(stats[k]["spans_xyz"] == [True] * 3 for k in ("solid", "void"))
    assert stats["solid"]["fraction"] == solid.mean()
    assert (solid != (raw < 0.0)).mean() == stats["flipped"]
    with np.load(OUT / "masks.npz") as masks:
        for t in THICK:
            np.testing.assert_array_equal(
                ~solid[-int(np.ceil(N * t / 8)) :].any(0)[::-1], masks[f"screen_0_{t}"]
            )
    mesh = json.loads((OUT / "mesh.json").read_text())
    assert mesh["opposite_edges"] and mesh["manifold"] == "Error.NoError"
    assert (OUT / "Spinodoid-25.4mm.stl").stat().st_size == 84 + 50 * mesh["triangles"]
    with gzip.open(DIR / "Specimen.ply.gz") as stream, np.load(OUT / "triangles.npz") as src:
        while True:
            line = stream.readline()
            assert line
            if line == b"end_header\n":
                break
        v = np.frombuffer(stream.read(12 * mesh["vertices"]), dtype="<f4").reshape(-1, 3)
        t = np.frombuffer(stream.read(), dtype=[("n", "u1"), ("idx", "<3i4")])
        assert np.all(t["n"] == 3)
        np.testing.assert_allclose(v, src["xyz"] / SIDE - 0.5)
        np.testing.assert_array_equal(t["idx"], src["indices"])
    print("PASS geometry, DDA, STL length, Falcor PLY readback")


def results():
    html = (OUT / "report.html").read_text(encoding="utf8")
    data = json.JSONDecoder().raw_decode(html.split("const D=", 1)[1])[0]
    for key in ("scores", "geometry", "layers", "reference"):
        assert data[key] == read(OUT / (key + ".csv"))
    assert data["batchScore"] == read(OUT / "cohort-scores.csv")
    assert base64.b64decode(data["photo"].split(",")[1]) == (OUT / "specimen.png").read_bytes()
    assert len(data["batch"]) == len(ANGLES) * len(THICK)
    assert all(int(x["count"]) == 32 for x in data["batch"])
    assert len(data["lighting"]) == 8
    samples = data["samples"]
    rows = read(OUT / "native.csv")
    assert len(rows) == len(LEVELS) * len(MODES) * len(ANGLES) * len(THICK)
    for row in rows:
        level, method, a, t = [row[k] for k in ("level", "method", "angle", "eighth")]
        pair = a + "-" + t
        js = samples[pair][level][method]
        with (
            np.load(OUT / "native" / f"{method}-{level}-{pair}.npz") as src,
            np.load(OUT / "camera" / f"ref-{pair}.npz") as ref,
        ):
            valid = ref["roi"]
            pred = src["image"]
            assert int(src["spp"]) == 256 and not src["reflect"]
            assert (
                pred.shape == (256, 256)
                and np.isfinite(pred).all()
                and pred.min() >= 0
                and pred.max() <= 1.002
            )
            np.testing.assert_allclose(js["t"], 100.0 * pred[valid].mean(dtype=float), atol=1.0e-6)
            np.testing.assert_allclose(js["error"], js["t"] - samples[pair][level]["value"], atol=1.0e-6)
            if level in ("8", "16"):
                np.testing.assert_allclose(float(row["reference"]), ref["image"][valid].mean(dtype=float))
    for a in (0, 20):
        with np.load(OUT / f"mesh-{a}.npz") as src:
            assert int(src["angle"]) == a and np.max(src["projection_spread"]) < 0.01
    for level in LEVELS:
        for method in MODES:
            sub = [float(r["area_mae_pp"]) for r in rows if r["level"] == level and r["method"] == method]
            assert len(sub) == 16
            (score,) = [
                r
                for r in data["scores"]
                if r["test"] == "native" and r["level"] == level and r["method"] == method
            ]
            np.testing.assert_allclose(np.mean(sub), float(score["area_mae_pp"]))
    print("PASS all", len(rows), "native measurements, 8 reflection pairs and embedded tables")


if __name__ == "__main__":
    check_slabs()
    geometry()
    results()
