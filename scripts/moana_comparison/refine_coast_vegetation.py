"""Bake only the 8x M1 vegetation replacement region on the original coast lattice."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from bake_coast_vegetation import BAKER, NAME, check, layout, vegetation_source
from bake_refined import commit_free


LOW = (480, 448, 496)
HIGH = (608, 576, 624)
SCALE = 8
DIVISIONS = 16
INDEX = (4, 4, 4)


def padded_grid(original):
    *origin, pitch, nx, ny, nz = layout(original)
    width = HIGH[0] - LOW[0]
    shift = tuple(lo - index * width for lo, index in zip(LOW, INDEX))
    if not all(hi - lo == width and pad <= 0 and pad + width * DIVISIONS >= n
               for lo, hi, pad, n in zip(LOW, HIGH, shift, (nx, ny, nz))):
        raise ValueError("The padded cube must contain the original grid")
    return (*(x + s * pitch for x, s in zip(origin, shift)), pitch / SCALE, *((width * SCALE * DIVISIONS,) * 3))


def bake(out, source, original, assets, grid):
    out.mkdir(parents=True, exist_ok=True)
    cmd = list(map(str, [
        BAKER, source, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
        "--grid-layout", *padded_grid(original), "--grid-block", DIVISIONS, *INDEX,
        "-s", 1024, "--lod-levels", 3, "--clip-tile-size", 8, "--tile-workers", 12,
        "--max-polygons-per-node", 0, "--clip-backend", "cpu", "--projection-backend", "cpu",
        "--no-visibility-bitmask", "--clean", "--threads", 24,
        "--tile-checkpoints", out / "checkpoints", "--tmp-dir", out / "scratch", "-o", grid,
    ]))
    (out / "command.json").write_text(json.dumps(cmd, indent=2))
    with (out / "bake.log").open("ab") as log:
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
            print("Baking M1 coast", proc.pid, out / "bake.log", flush=True)
            while proc.poll() is None:
                if commit_free() < 3:
                    proc.terminate()
                    raise RuntimeError("Low system commit headroom. Rerun to resume saved tiles.")
                time.sleep(2)
            if proc.returncode:
                raise RuntimeError(f"Coast bake failed, see {out / 'bake.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root, assets = args.root.resolve(), args.assets.resolve()
    source = root / "grids" / NAME / "source.pbrt"
    original = source.with_name(NAME + ".bin")
    if source.read_text(encoding="utf-8-sig") != vegetation_source(assets):
        raise ValueError("Expected vegetation-only geometry")
    out = root / "refined/M1-coast/fine"
    grid = out / (NAME + "-M1.bin")
    if not args.check_only and not grid.with_suffix(".bin.meta").exists():
        bake(out, source, original, assets, grid)
    *origin, pitch, _, _, _ = layout(original)
    *corner, fine_pitch, nx, ny, nz = layout(grid)
    expected = [x + n * pitch for x, n in zip(origin, LOW)]
    if (fine_pitch != pitch / SCALE or max(abs(x - y) for x, y in zip(expected, corner)) > 0.01
            or (nx, ny, nz) != tuple((hi - lo) * SCALE for hi, lo in zip(HIGH, LOW))):
        raise ValueError("Fine coast grid is not aligned with the region removed from the coarse grid")
    print(json.dumps(dict(check(grid), origin=corner, low=LOW, high=HIGH), indent=2))


if __name__ == "__main__":
    main()
