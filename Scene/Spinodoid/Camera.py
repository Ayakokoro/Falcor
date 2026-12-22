"""Native-view ground truth from voxel DDA with matched tent reconstruction."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from Design import OUT, N, ANGLES, THICK
from Measure import Probe, unpack


def rays(w, span, distance, angle, eighth, x, y):
    """Pinhole rays expressed in the coordinates of the original, uncut grid."""
    s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    z = N * eighth / 8
    eye = np.array([0.5 * N - N * distance * s, 0.5 * N, N - 0.5 * z + N * distance * c])
    u = (x / w - 0.5) * span / distance
    v = (0.5 - y / w) * span / distance
    d = np.column_stack([s + u * c, v, -c + u * s])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    low = np.array([0.0, 0.0, N - z])
    with np.errstate(divide="ignore"):
        t0, t1 = (low - eye) / d, (N - eye) / d
    enter = np.minimum(t0, t1).max(1)
    leave = np.maximum(t0, t1).min(1)
    valid = leave > enter
    through = valid & (t1[:, 2] == enter) & (t0[:, 2] == leave)
    origin = np.clip(eye + d * enter[:, None], low, N)
    return origin, d, leave - enter, valid, through


def roi(camera):
    w = camera[0]
    y, x = np.mgrid[:w, :w].reshape(2, -1) + 0.5
    return np.logical_and.reduce(
        [rays(*camera, x + dx, y + dy)[-1] for dx in (-1.0, 1.0) for dy in (-1.0, 1.0)]
    ).reshape(w, w)


def tent(q):
    return np.where(q < 0.5, np.sqrt(2.0 * q) - 1.0, 1.0 - np.sqrt(2.0 * (1.0 - q)))


def image(probe, camera, k, seed):
    w = camera[0]
    y, x = np.mgrid[:w, :w].reshape(2, -1) + 0.5

    def one(i):
        rng = np.random.default_rng(seed + i)
        dx, dy = tent((rng.random((2, len(x))) + np.array([i % k, i // k])[:, None]) / k)
        o, d, length, valid, _ = rays(*camera, x + dx, y + dy)
        result = np.ones(len(x), bool)
        result[valid] = probe(o[valid], d[valid]) >= length[valid]
        return result

    with ThreadPoolExecutor(max_workers=6) as pool:
        return np.mean(list(pool.map(one, range(k * k))), axis=0, dtype=np.float32).reshape(w, w)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--strata", type=int, default=8)
    p.add_argument("--angles", nargs="+", type=int, default=ANGLES)
    p.add_argument("--depths", nargs="+", type=int, default=THICK)
    p.add_argument("--out", default="camera")
    args = p.parse_args()
    probe = Probe(unpack())
    folder = OUT / args.out
    folder.mkdir(exist_ok=True, parents=True)
    for a in args.angles:
        for t in args.depths:
            camera = (args.width, 1.48, 32.0, a, t)
            keep = roi(camera)
            ref = image(probe, camera, args.strata, 75801)
            assert np.all((ref >= 0.0) & (ref <= 1.0)) and keep.sum() > 100
            np.savez_compressed(
                folder / f"ref-{a}-{t}.npz", image=ref, roi=keep, settings=camera, spp=args.strata**2
            )
            print(a, t, int(keep.sum()), round(float(ref[keep].mean()), 6))


if __name__ == "__main__":
    main()
