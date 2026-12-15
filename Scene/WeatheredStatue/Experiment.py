"""Reproduce the WeatheredStatue material and geometry comparison in Falcor."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build"
ROOT = BUILD / "WeatheredStatue"
BAKER = BUILD / "windows-vs2022/bin/Release/MeshSDFBake.exe"
MESH = HERE / "StatueClosed.obj"


def bake(fine, grid, force=False):
    folder = ROOT / "fields"
    folder.mkdir(parents=True, exist_ok=True)
    asset = folder / f"statue-{fine}-{grid}.vdb"
    if (not force and asset.is_file() and asset.stat().st_size > 0
            and asset.stat().st_mtime >= max(MESH.stat().st_mtime, BAKER.stat().st_mtime)):
        print("Reusing", asset, flush=True)
        return

    # The VDB shading path expects a material grid. The experiment replaces
    # RGB at the hit and never samples the original 16K texture.
    import numpy as np
    from Compare import write_png
    with tempfile.TemporaryDirectory(dir=folder) as d:
        white = Path(d) / "white.png"
        write_png(white, np.full((2, 2, 3), 255, dtype=np.uint8))
        output = Path(d) / asset.name
        subprocess.run([BAKER, MESH, output, "-r", str(fine), "--material",
                        "--material-resolution", "16", "--coarse-material-resolution", "16",
                        "--albedo", white, "--samples-per-cell", "16", "--fit-lod",
                        "--coarse-resolution", str(grid)], check=True)
        output.replace(asset)
    print("Baked", asset, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "bake", "reference", "render", "report"), default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "high")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--fine", type=int, default=256)
    parser.add_argument("--grid", type=int, nargs="+", default=[128, 64, 32])
    parser.add_argument("--force-bake", action="store_true")
    views = ["full", "close"]
    materials = ["Lambert", "Glossy", "Metal"]
    parser.add_argument("--view", nargs="+", choices=views, default=views)
    parser.add_argument("--material", nargs="+", choices=materials, default=materials)
    args = parser.parse_args()
    if any(g < 2 or g >= args.fine for g in args.grid):
        parser.error("Each coarse resolution must be at least 2 and below the fine resolution.")
    if args.size < 8 or args.samples < 1:
        parser.error("Require size >= 8 and samples >= 1.")

    common = ["--out", str(args.out.resolve()), "--view", *args.view, "--material", *args.material]
    sampling = ["--size", str(args.size), "--samples", str(args.samples)]
    grids = ["--grid", *map(str, args.grid)]
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    def run(script, *options):
        subprocess.run([sys.executable, "-B", HERE / script, *common, *options], check=True)

    if args.stage in ("all", "bake"):
        for grid in args.grid:
            bake(args.fine, grid, args.force_bake)
    if args.stage in ("all", "reference"):
        run("MeshReference.py", *sampling)
    if args.stage in ("all", "render"):
        run("RenderGPIS.py", *sampling, "--fine", str(args.fine), *grids)
    if args.stage in ("all", "report"):
        run("Compare.py", *grids)


if __name__ == "__main__":
    main()
