"""Render a distinct PBRT reference and three randomized ZSobol sweeps per M1 crop."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenEXR


ROOT = Path(__file__).resolve().parents[3]
CAPTURES = ROOT / "captures"
SOURCES = {
    "original": CAPTURES / "moana-shrub-512",
    "moana": CAPTURES / "moana-transfer/moana",
}
SEEDS = (0, 38579, 62851)
SPPS = tuple(2**i for i in range(10))
JOBS = [("ref", 4096, 312031)] + [
    (f"{i}-{spp}", spp, seed)
    for i, seed in enumerate(SEEDS) for spp in SPPS
]


def batch_size(maximum):
    # PBRT retains a large distribution for each image light until process exit.
    # MEMORYSTATUSEX has two DWORDs (length and load) and seven ULONGLONGs.
    status = (ctypes.c_uint64 * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return min(2, maximum)
    available = status[4] / 2**30  # ullAvailPageFile, remaining system commit in GiB
    return min(maximum, max(1, int((available - 5) // 1.6)))


def scene_headers(src, out):
    header = (src / "cluster-pb-normal.pbrt").read_text(encoding="utf-8")
    old_file = (src / "cluster-pb-normal.exr").as_posix()
    old_sampler = 'Sampler "zsobol" "integer pixelsamples" [ 512 ]'
    if header.count(old_file) != 1 or header.count(old_sampler) != 1:
        raise ValueError(f"Unexpected cluster setup in {src}")
    for name, spp, seed in JOBS:
        film = (out / f"{name}.exr").as_posix()
        sampler = f'Sampler "zsobol" "integer pixelsamples" [ {spp} ] "integer seed" [ {seed} ]'
        path = out / f"{name}.pbrt"
        text = header.replace(old_file, film).replace(old_sampler, sampler)
        yield name, spp, seed, path, text, film


def render(src, out, threads, maximum, resume):
    entries = src / "cluster-entries-normal.txt"
    if not entries.is_file():
        raise FileNotFoundError(entries)
    headers = []
    for _, spp, _, path, text, film in scene_headers(src, out):
        if resume and Path(film).is_file() and path.is_file() and path.read_text(encoding="utf-8") == text:
            try:
                prior = OpenEXR.File(film)
                if prior.header()["samplesPerPixel"] == spp and np.isfinite(prior.channels()["RGB"].pixels).all():
                    continue
            except (RuntimeError, KeyError, OSError):
                print(f"Re-rendering incomplete file {film}", flush=True)
        path.write_text(text, encoding="utf-8")
        headers.append(str(path))
    config = json.loads((SOURCES["original"] / "cluster-cmd.json").read_text(encoding="utf-8-sig"))
    env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=config[config.index("--pbrt-root") + 1])
    env["PATH"] = os.pathsep.join([
        "E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin",
        str(ROOT / "LargeSceneVoxelization/build/Release"), env["PATH"],
    ])
    cmd = [str(ROOT / "build/moana-batch-pbrt/moana-pbrt.exe"),
           "--render-coord-sys", "world", "--nthreads", str(threads)]
    print(f"Rendering {out}", flush=True)
    start = time.perf_counter()
    with (out / "batch.log").open("ab" if resume else "wb") as log:
        while headers:
            batch = headers[:batch_size(maximum)]
            print(f"{len(headers)} left, next {len(batch)} from {Path(batch[0]).stem}", flush=True)
            subprocess.run([*cmd, *batch], env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
            del headers[:len(batch)]
    print(f"Rendered {out} in {time.perf_counter()-start:.2f}s", flush=True)


def validate(src, out):
    old = OpenEXR.File(str(src / "cluster-pb-normal.exr"))
    meta = old.header()
    images = {}
    rows = []
    for name, spp, seed, path, text, film in scene_headers(src, out):
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Unexpected scene or sampler configuration in {path}")
        file = OpenEXR.File(film)
        hdr = file.header()
        for key in ("worldToCamera", "worldToNDC", "displayWindow", "dataWindow"):
            if not np.array_equal(meta[key], hdr[key]):
                raise ValueError(f"Changed {key} in {name}")
        rgb = file.channels()["RGB"].pixels
        if (hdr["samplesPerPixel"] != spp or rgb.shape != (96, 128, 3)
                or not np.isfinite(rgb).all() or rgb.max() <= 0):
            raise ValueError(f"Invalid EXR in {name}")
        images[name] = rgb
        rows.append(dict(name=name, spp=spp, seed=seed, seconds=hdr["renderTimeSeconds"]))
    for spp in SPPS:
        for i in range(len(SEEDS)):
            for j in range(i):
                if np.array_equal(images[f"{i}-{spp}"], images[f"{j}-{spp}"]):
                    raise ValueError(f"Seeds yielded identical images at {spp} spp")
    delta = np.abs(images["0-512"] - old.channels()["RGB"].pixels)
    receipt = dict(source=str(src), dataWindow=np.asarray(meta["dataWindow"]).tolist(),
                   displayWindow=np.asarray(meta["displayWindow"]).tolist(),
                   old512MaxDelta=float(delta.max()), old512MeanDelta=float(delta.mean()), renders=rows)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Validated {out}, old 512 spp max difference {delta.max()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=SOURCES)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=6, choices=range(1, 32))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    cases = [args.case] if args.case else list(SOURCES)
    for case in cases:
        output = CAPTURES / "moana-spp" / case / "pbrt"
        if not args.validate_only:
            output.mkdir(parents=True, exist_ok=True)
            render(SOURCES[case], output, args.threads, args.batch_size, args.resume)
        validate(SOURCES[case], output)
