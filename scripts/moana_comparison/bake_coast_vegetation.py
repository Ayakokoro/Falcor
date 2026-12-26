"""Bake the M1 shoreline vegetation without the sand drawn by the triangle pass.

Uses the original isCoastline grid layout so removing the ground does not change
the sampling scale. Rerun to resume interrupted CPU tiles, or use --check-only.
"""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess


REPO = Path(__file__).resolve().parents[2]
BAKER = REPO / "LargeSceneVoxelization/build/Release/LargeSceneVoxelization.exe"
NAME = "isCoastlineVegetation"


def vegetation_source(assets):
    entry = (assets / "isCoastline/isCoastline.pbrt").read_text(encoding="utf-8-sig")
    # The two PLYs share a single object. Keep objects.pbrt for the XGen archives.
    entry, count = re.subn(r'(?m)^(\s*)ObjectInstance "isCoastline"(?=\s*$)',
                           r'\1# sand supplied as triangles', entry)
    if count != 1:
        raise ValueError("Expected a single isCoastline ground instance")
    for group in ("xgGrass", "xgPalmDebris", "xgFibers"):
        path = f"isCoastline/{group}/isCoastline_{group}.pbrt"
        if entry.count(f'Include "{path}"') != 1 or not (assets / path).is_file():
            raise ValueError(f"Missing or duplicate vegetation group {path}")
    return 'WorldBegin\nInclude "materials.pbrt"\n' + entry


def layout(grid, depth=10):
    with grid.open("rb") as stream:
        header = struct.unpack("<6f3I", stream.read(36))
    if header[3:6] != (header[3],) * 3 or header[6:] != (1 << depth,) * 3:
        raise ValueError(f"Unexpected M1 grid dimensions in {grid}")
    return (*header[:4], *header[6:])


def check(grid, original=None, *, lod_levels=3, expected_depth=10, visibility_mask=False):
    grid_layout = layout(grid, expected_depth)
    if original is not None and grid_layout != layout(original, expected_depth):
        raise ValueError("Original and vegetation grids are misaligned")
    header_size = 60 + 4 * (expected_depth + 1)
    with grid.open("rb") as stream:
        header = stream.read(header_size)
    depth, *levels = struct.unpack_from(f"<{expected_depth + 2}I", header, 56)
    payloads = struct.unpack_from("<Q", header, 40)[0]
    size = grid.stat().st_size
    baked = levels[::-1][:1 + lod_levels]
    if (depth != expected_depth or levels[0] != 1 or not payloads or sum(baked) != payloads
            or size != header_size + sum(levels) * 12 + payloads * 176):
        raise ValueError("Invalid vegetation voxel hierarchy")
    meta = dict(line.split("=", 1) for line in grid.with_suffix(".bin.meta").read_text().splitlines() if line)
    if (int(meta["generatedLodLevels"]) != lod_levels or int(meta["totalNodes"]) != sum(levels)
            or int(meta["binarySize"]) != size):
        raise ValueError("Mismatched vegetation metadata")
    material = grid.with_suffix(".bin.vmat")
    with material.open("rb") as stream:
        h = struct.unpack("<8I4Q4I", stream.read(80))
    pool = material.stat().st_size - 80 - payloads * 12
    if (h[:8] != (0x32544D56, 2, 80, 12, payloads, 8, depth, lod_levels) or h[8] != size
            or h[10] != (48 + 68 * payloads if visibility_mask else 0)
            or pool % 44 or not 0 < pool <= 44 * 8 * payloads):
        raise ValueError("Invalid or mismatched vegetation material sidecar")
    if visibility_mask:
        mask = grid.with_suffix(".bin.vbm")
        with mask.open("rb") as handle:
            header = struct.unpack("<8I2Q", handle.read(48))
        if (header != (0x314D4256, 1, 48, 68, 4, 32, payloads, 0, size, h[9])
                or mask.stat().st_size != h[10]):
            raise ValueError("Missing or mismatched visibility records")
    return dict(grid=str(grid), levels=baked, payloads=payloads, pitch=grid_layout[3],
                active_lobes=pool // 44, bytes=size + material.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    out = args.root.resolve() / "grids" / NAME
    original = out.parent / "isCoastline/isCoastline.bin"
    grid = out / (NAME + ".bin")
    src = out / "source.pbrt"
    assets = args.assets.resolve()
    source = vegetation_source(assets)
    if src.exists() and src.read_text(encoding="utf-8-sig") != source:
        raise ValueError(f"Unexpected existing vegetation input {src}")
    if not args.check_only and not grid.with_suffix(".bin.meta").exists():
        out.mkdir(parents=True, exist_ok=True)
        if not src.exists():
            src.write_text(source, encoding="utf-8")
        cmd = list(map(str, [
            BAKER, src, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
            "--grid-layout", *layout(original), "-s", 1024, "--lod-levels", 3,
            "--clip-tile-size", 8, "--tile-workers", 10, "--max-polygons-per-node", 0,
            "--clip-backend", "cpu", "--projection-backend", "cpu", "--no-visibility-bitmask",
            "--clean", "--threads", 20, "--tile-checkpoints", out / "checkpoints",
            "--tmp-dir", out / "scratch", "-o", grid,
        ]))
        (out / "command.json").write_text(json.dumps(cmd, indent=2))
        print("Baking vegetation. Progress log", out / "bake.log", flush=True)
        with (out / "bake.log").open("ab") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not src.is_file():
        raise FileNotFoundError(src)
    print(json.dumps(check(grid, original), indent=2))


if __name__ == "__main__":
    main()
