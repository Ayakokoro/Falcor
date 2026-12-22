"""Direct light through black walls. Ray coordinates use 500 units per cube."""

import argparse
import csv
import sys

import numpy as np

from Design import HERE, OUT, SIDE, N, ANGLES, THICK, dependencies
from Screen import unpack

sys.path.insert(0, str(HERE.parent / "Poplar/LongRange"))
import Rays

assert N == 500  # common spatial coordinates of the native DDA and CUDA fitter


class Probe(Rays.Probe):
    def __init__(self, solid):
        assert solid.shape == (N, N, N)
        self.lib = Rays.Reference.native()
        self.volume = np.ascontiguousarray(solid.transpose(2, 1, 0), np.uint8)


class MeshProbe:
    """Trace the exact triangles exported to STL. All starts must be on a cut face."""

    def __init__(self):
        dependencies()
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        self.scene = rtcore_scene.EmbreeScene()
        with np.load(OUT / "triangles.npz") as data:
            v = np.ascontiguousarray(data["xyz"] * (N / SIDE), "f")
            t = np.ascontiguousarray(data["indices"], "i")
        self.mesh = TriangleMesh(self.scene, v, t)

    def __call__(self, o, d):
        assert np.all((o == N).any(1) | (o == 0.0).any(1))
        t = self.scene.run(np.ascontiguousarray(o - d, "f"), np.ascontiguousarray(d, "f"), query="DISTANCE")
        return np.where(t > 1.0e20, np.inf, np.maximum(0.0, t - 1.0))


def direction(degrees, azimuth=0.0):
    a, b = np.deg2rad(degrees), np.deg2rad(azimuth)
    return np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), -np.cos(a)], -1)


def lines(uv, depth, degrees, azimuth=0.0):
    """Uniform entry positions from which the ray reaches the opposite Z cut."""
    d = np.broadcast_to(direction(degrees, azimuth), (len(uv), 3))
    dist = N * depth / -d[:, 2]
    delta = d[:, :2] * dist[:, None]
    widths = N - abs(delta)
    assert np.all(widths > 0.0)
    xy = np.maximum(-delta, 0.0) + widths * uv
    start = np.column_stack([xy, np.full(len(uv), float(N))])
    return start, d, dist


def front(probe, uv, depth, degrees, azimuth=0.0):
    o, d, length = lines(uv, depth, degrees, azimuth)
    hit = probe(o, d)
    return np.column_stack([o, d, length, hit]).astype("f")


def offsets(rng, n):
    y, x = np.mgrid[:n, :n]
    return (np.column_stack([x.ravel(), n - y.ravel() - 1]) + rng.random((n * n, 2))) / n


def write(rows, path):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reference(n=N):
    probes = {
        "screen": Probe(unpack()),
        "raw": Probe(np.load(OUT / "raw.npy", mmap_mode="r") < 0.0),
        "mesh": MeshProbe(),
    }
    probes["screen"].check()
    rows = []
    uv = offsets(np.random.default_rng(1018), n)
    images = {}
    for angle in ANGLES:
        for eighth in THICK:
            o, d, length = lines(uv, eighth / 8, angle)
            clear = {k: p(o, d) >= length for k, p in probes.items()}
            data = {k: float(a.mean()) for k, a in clear.items()}
            for k, a in clear.items():
                images[f"{k}_{angle}_{eighth}"] = a.reshape(n, n)
            for k in ("raw", "mesh"):
                data[k + "_flip"] = float((clear[k] != clear["screen"]).mean())
            row = dict(
                angle=angle,
                eighth=eighth,
                depth_mm=SIDE * eighth / 8,
                distance_mm=length[0] * SIDE / N,
                **data,
            )
            rows.append(row)
            print("angle", angle, "depth", eighth, "T", *[round(x, 5) for x in data.values()])
    if n == N:
        a = unpack()
        for eighth in THICK:
            expected = ~a[-int(np.ceil(N * eighth / 8)) :, :, :].any(0)
            np.testing.assert_array_equal(images[f"screen_0_{eighth}"], expected[::-1])
    write(rows, OUT / "reference.csv")
    np.savez_compressed(OUT / "masks.npz", **images)


def training():
    # An even mixture of interior/boundary flights in arbitrary directions
    # and rays entering the +Z face at a continuum of angles and thicknesses.
    probe = Probe(unpack())
    rng = np.random.default_rng(554183)
    batches = []
    m = 65536
    for j in range(16):
        batches.append(Rays.training(probe, m, rng))
        a = rng.uniform(0.05, 39.0, m) * rng.uniform(0.1, 1.0, m) ** 0.33
        b = rng.uniform(-180.0, 180.0, m)
        b[: m // 3] = 0.0
        z = rng.uniform(0.015, 1.0, m)
        z[: m // 2] = np.exp(rng.uniform(np.log(0.015), 0.0, m // 2))
        batches.append(front(probe, rng.random((m, 2)), z, a, b))
    train = np.concatenate(batches)
    np.save(OUT / "train.npy", train)
    print("training", train.shape, "T", (train[:, 7] > train[:, 6]).mean())
    # Independent random offsets for the group-mean loss, also kept away
    # from all discrete test angles and thicknesses.
    groups = []
    for tilt in (1.0, 4.0, 7.0, 13.0, 17.0, 24.0, 29.0, 38.0):
        for z in (0.044, 0.094, 0.162, 0.224, 0.32, 0.46, 0.71, 0.93):
            for b in (0.0, 90.0, 150.0, -37.0):
                groups.append(front(probe, rng.random((2048, 2)), z, tilt, b))
    groups = np.stack(groups)
    np.save(OUT / "groups.npy", groups)
    print("group training", groups.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["all", "training", "reference"], default="all")
    args = p.parse_args()
    if args.mode != "training":
        reference()
    if args.mode != "reference":
        training()
