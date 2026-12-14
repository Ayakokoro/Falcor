"""Rebake the two isMountainB regions visible in the 1280 x 540 Frame 90 view."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

from bake_coast_vegetation import layout
from bake_refined import assets, commit_free, exe, inspect_region, root, src


# Origin and edge in the original 1024-cube, followed by linear refinement.
REGIONS = {"right": ((480, 344, 928), 64, 4), "center": ((512, 408, 560), 256, 2)}
OUT = root / "refined/frame90"
BASE = root / "subset/M1/detail/lambert/hybrid/refined/scene-coast.json"
ORIGINAL = root / "refined/M1-corner/coarse/isMountainB.bin"
COARSE = OUT / "coarse/isMountainB.bin"


def cut_regions():
    from cut_coarse import cut

    boxes = [(low, tuple(v + width for v in low)) for low, width, _ in REGIONS.values()]
    if not COARSE.with_suffix(".bin.meta").is_file():
        cut(ORIGINAL, COARSE, *boxes[0], additional_boxes=boxes[1:])


def occupied(path, level):
    """Coordinates in breadth-first order, including structural levels."""
    import numpy as np
    from prepare_refined import spatial_levels

    _, counts, tree = spatial_levels(path)
    xyz = np.zeros((1, 3), dtype=np.int32)
    start = 0
    for count in counts[:level]:
        masks = tree[start:start+count, 1]
        parent, octant = np.nonzero(masks[:, None] & (1 << np.arange(8, dtype=np.uint32)))
        xyz = 2 * xyz[parent] + ((octant.astype(np.int32)[:, None] >> np.arange(3, dtype=np.int32)) & 1)
        start += count
    return xyz


def verify_coarse():
    import numpy as np

    if layout(ORIGINAL) != layout(COARSE) or layout(ORIGINAL) != layout(src / "isMountainB.bin"):
        raise ValueError("Mismatched mountain grid layout")
    original = occupied(ORIGINAL, 10)
    keep = np.ones(len(original), dtype=bool)
    removed = {}
    for name, (low, width, _) in REGIONS.items():
        inside = np.all((original >= low) & (original < np.array(low) + width), axis=1)
        if not inside.any() or not keep[inside].all():
            raise ValueError(f"Empty or overlapping region {name}")
        keep[inside] = False
        removed[name] = original[inside] - low
    if not np.array_equal(occupied(COARSE, 10), original[keep]):
        raise ValueError("Coarse grid changed outside the two cuts or still overlaps them")
    return removed


def publish(grids):
    import numpy as np

    if grids.keys() != REGIONS.keys():
        raise ValueError("Both fine grids are required to fill the cuts")
    scene = json.loads(BASE.read_text(encoding="utf-8-sig"))
    prototypes = scene["prototypes"]
    if (not Path(prototypes[1]["file"]).samefile(ORIGINAL)
            or scene["instances"] != [dict(prototype=i) for i in range(len(prototypes))]):
        raise ValueError("Expected the refined M1 scene with identity placements")
    removed = verify_coarse()
    prototypes[1]["file"] = COARSE.as_posix()
    report = {}
    for name, path in grids.items():
        _, width, _ = REGIONS[name]
        # The two octrees have different roots. Compare in original leaf units.
        old, new = removed[name], occupied(path, width.bit_length() - 1)
        old_keys, new_keys = [np.ravel_multi_index(xyz.T, (width,) * 3) for xyz in (old, new)]
        missing = np.setdiff1d(old_keys, new_keys, assume_unique=True)
        extra = np.setdiff1d(new_keys, old_keys, assume_unique=True)
        print(name, len(old), "original cells,", len(missing), "missing,", len(extra), "extra", flush=True)
        report[name] = dict(original=len(old), replacement=len(new), missing=len(missing), extra=len(extra))
        # Re-clipping on a shifted float grid can change grazing intersections.
        # Check both directions and reject gaps larger than one original cell.
        for diff, other in ((missing, new), (extra, old)):
            if not len(diff):
                continue
            mask = np.zeros((width + 2,) * 3, dtype=bool)
            mask[tuple(other.T + 1)] = True
            xyz = np.unravel_index(diff, (width,) * 3)
            neighbors = np.lib.stride_tricks.sliding_window_view(mask, (3, 3, 3))
            if not neighbors[xyz].any(axis=(1, 2, 3)).all():
                raise ValueError(f"Spatial coverage mismatch in {name}")
        scene["instances"].append(dict(prototype=len(prototypes)))
        prototypes.append(dict(file=path.as_posix()))
    for proto in prototypes:
        for suffix in ("", ".meta", ".vmat"):
            Path(proto["file"] + suffix).resolve(strict=True)
    here = Path(__file__).resolve().parent
    for script in ("open_hybrid.py", "open_frame90.py"):
        shutil.copyfile(here / script, OUT / script)
    (OUT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = OUT / "scene-frame90.json"
    manifest.write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    print(manifest, flush=True)


def bake(name, check_only):
    low, width, scale = REGIONS[name]
    *origin, pitch, nx, ny, nz = layout(src / "isMountainB.bin")
    # Shift a padded parent grid so the desired region is exactly one block.
    index = tuple((v + width - 1) // width for v in low)
    shift = tuple(v - i * width for v, i in zip(low, index))
    padded = tuple(o + s * pitch for o, s in zip(origin, shift))
    if any(v % 8 or v < 0 or v + width > n for v, n in zip(low, (nx, ny, nz))):
        raise ValueError("Expected a region aligned to the coarsest stored LOD")
    folder = OUT / name
    grid = folder / f"mountainB-{name}.bin"
    cmd = list(map(str, [
        exe, src / "source.pbrt", "--pbrt-root", assets, "--pbrt-diffuse-fallback",
        "--grid-layout", *padded, pitch / scale, *((2048 * scale,) * 3),
        "--grid-block", 2048 // width, *index, "-s", 1024, "-l", 3,
        "--clip-tile-size", 8, "--tile-workers", 12, "--threads", 24,
        "--clip-backend", "cpu", "--projection-backend", "cpu", "--max-polygons-per-node", 0,
        "--no-visibility-bitmask", "--clean", "--tile-checkpoints", folder / "checkpoints",
        "--tmp-dir", folder / "scratch", "-o", grid,
    ]))
    record = folder / "command.json"
    if record.exists() and json.loads(record.read_text()) != cmd:
        raise ValueError(f"Different command in {folder}. Choose a new output directory.")
    if not check_only and not grid.with_suffix(".bin.meta").exists():
        folder.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(cmd, indent=2))
        log = folder / f"bake-{time.time_ns()}.log"
        with log.open("wb") as stream, subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT) as proc:
            print("Baking", name, proc.pid, log, flush=True)
            while proc.poll() is None:
                if commit_free() < 3:
                    proc.terminate()
                    raise RuntimeError("Low commit headroom. Rerun to resume completed tiles.")
                time.sleep(2)
            if proc.returncode:
                raise RuntimeError(f"Bake failed, see {log}")
    result = inspect_region(grid, low, width, scale)
    print(name, json.dumps(result), flush=True)
    return grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Check completed grid files without writing")
    mode.add_argument("--cut-only", action="store_true", help="Prepare the coarse grid while baking")
    mode.add_argument("--assemble-only", action="store_true", help="Use completed bakes to prepare the scene")
    parser.add_argument("--region", choices=REGIONS)
    args = parser.parse_args()
    if args.region and (args.cut_only or args.assemble_only):
        parser.error("Both regions are required to cut or assemble the scene")
    if args.cut_only:
        cut_regions()
    else:
        keys = [args.region] if args.region else REGIONS
        grids = {key: bake(key, args.check_only or args.assemble_only) for key in keys}
        if not args.region and not args.check_only:
            cut_regions()
            publish(grids)
