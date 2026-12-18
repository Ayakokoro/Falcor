"""Refine the upper-left MountainB vegetation in M1 without changing the A-E preset.

Run with --bake to create missing grids. With no mode flag, validate the
staged grids and assemble both presets. --check-only performs no writes.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from bake_coast_vegetation import BAKER
from bake_mountain_b_vegetation import NAME, install, source_text
from cut_coarse import cut
from mountain_b.verify import BOXES, Grid, ORIGIN, PITCH, check_boxes, morton, require


REGIONS = {"F": (9, 11, 27), "G": (10, 11, 27)}
ALL_BOXES = dict(BOXES, **{tag: (tuple(c * 32 for c in idx), 32) for tag, idx in REGIONS.items()})
NEW_COARSE = "cut/coarse.bin"


def bake(previous, folder, assets):
    source = previous / "source.pbrt"
    require(source.read_text(encoding="utf-8-sig") == source_text(assets), "Unexpected plant input")
    # The vegetation-only bounds are smaller than the original world grid.
    # Explicitly use its origin and pitch rather than fitting a new grid.
    for tag, index in REGIONS.items():
        work = folder / tag
        target = work / (tag + ".bin")
        if target.with_suffix(".bin.meta").is_file():
            continue
        work.mkdir(exist_ok=True, parents=True)
        cmd = list(map(str, [
            BAKER, source, "--pbrt-root", assets, "--pbrt-diffuse-fallback",
            "--grid-layout", *ORIGIN, PITCH / 8, 8192, 8192, 8192, "--grid-block", 32, *index,
            "-s", 1024, "--lod-levels", 0, "--clip-tile-size", 8, "--tile-workers", 4, "--threads", 16,
            "--max-polygons-per-node", 0, "--no-visibility-bitmask", "--clip-backend", "cpu",
            "--projection-backend", "cpu", "--clean", "--tile-checkpoints", work / "checkpoints",
            "--tmp-dir", work / "scratch", "-o", target,
        ]))
        (work / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
        print("Baking", tag, "to", work, flush=True)
        with (work / "bake.log").open("ab") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (folder / NEW_COARSE).with_suffix(".bin.meta").exists():
        cut(previous / "coarse.bin", folder / NEW_COARSE, (288, 352, 864), (352, 384, 896))


def verify(previous, folder, occupancy):
    check_boxes(ALL_BOXES)
    old = Grid(previous / "coarse.bin", "coarse", 0)
    coarse = Grid(folder / NEW_COARSE, "coarse", 0, boxes=ALL_BOXES)
    report = {"oldCoarse": old.report, "coarse": coarse.report}
    keep = np.ones(len(old.keys), dtype=bool)
    for tag in REGIONS:
        fine = Grid(folder / tag / (tag + ".bin"), tag, 0, boxes=ALL_BOXES)
        low, width = ALL_BOXES[tag]
        start = morton(low)
        lo, hi = np.searchsorted(old.keys, [start, start + width**3])
        keep[lo:hi] = False
        # Each coarse cell spans 8^3 fine cells, i.e. nine Morton bits.
        projected = np.unique(fine.keys >> 9) + start
        require(np.array_equal(projected, old.keys[lo:hi]), f"Coarse coverage mismatch in {tag}")
        if occupancy is not None:
            expected = np.fromfile(occupancy / (tag + ".veg"), dtype="<u4")
            require(np.array_equal(fine.keys, expected), f"Unexpected vegetation occupancy in {tag}")
        report[tag] = dict(fine.report, replacedCoarseLeaves=int(hi-lo),
                           exactParentCoverage=True, independentOccupancyChecked=occupancy is not None)
        print(tag, len(fine.keys), "leaves replacing", hi-lo, "coarse leaves")
    require(np.array_equal(old.keys[keep], coarse.keys), "Incorrect coarse cut")
    require(np.array_equal(old.rec[keep, 1:], coarse.rec[:, 1:]), "Changed material directory")
    # Compare geometry and the variable-length lobe pools without duplicating the whole grid.
    for begin in range(0, len(keep), 65536):
        end = min(begin+65536, len(keep))
        a, b = np.searchsorted(coarse.keys, [old.keys[begin], old.keys[end-1] + 1])
        active = keep[begin:end]
        require(np.array_equal(old.geom[begin:end][active].view("<u4"), coarse.geom[a:b].view("<u4")),
                "Changed retained geometry")
        src = int(old.rec[begin, 0])
        dst = int(coarse.rec[a, 0]) if a < len(coarse.rec) else len(coarse.lobes)
        mask = np.repeat(active, old.sizes[begin:end])
        require(np.array_equal(old.lobes[src:src+len(mask)][mask].view("<u4"),
                               coarse.lobes[dst:dst+int(mask.sum())].view("<u4")), "Changed retained lobes")
    def gpu(r):
        return 12*r["nodes"] + 188*r["payloads"] + 76*r["activeLobes"]
    def disk(r):
        return r["geometryBytes"] + r["materialBytes"]
    parts = [report[key] for key in ("coarse", "F", "G")]
    report["netGpuBufferBytes"] = sum(map(gpu, parts)) - gpu(old.report)
    report["netGridBytes"] = sum(map(disk, parts)) - disk(old.report)
    report["retainedPayloadsBitIdentical"] = True
    print("Net GPU buffer bytes", report["netGpuBufferBytes"], "net grid bytes", report["netGridBytes"])
    return report


def scenes(previous, folder):
    result = {}
    for base, count, coarse_index in (("m1_mountain_b", 10, 1), ("mountain_b_vegetation", 6, 0)):
        path = previous / ("scene-" + base.replace("_", "-") + ".json")
        scene = json.loads(path.read_text(encoding="utf-8-sig"))
        prototypes = scene["prototypes"]
        require(len(prototypes) == count and scene["instances"] == [{"prototype": i} for i in range(count)],
                f"Unexpected prototype order in {path}")
        require(Path(prototypes[coarse_index]["file"]).samefile(previous / "coarse.bin"), "Wrong parent")
        prototypes[coarse_index] = dict(file=(folder / NEW_COARSE).as_posix(), maxLODLevel=0)
        for tag in REGIONS:
            scene["instances"].append(dict(prototype=len(prototypes)))
            prototypes.append(dict(file=(folder / tag / (tag + ".bin")).as_posix(), maxLODLevel=0))
        for item in prototypes:
            for ext in ("", ".meta", ".vmat"):
                Path(item["file"] + ext).resolve(strict=True)
        result[base + "_fg"] = scene
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    parser.add_argument("--assets", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--occupancy", type=Path, help="Directory with independently clipped F.veg and G.veg")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bake", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    previous = (args.root / "grids" / NAME).resolve(strict=True)
    folder = (args.out or previous.with_name(NAME + "FG")).resolve()
    require(previous != folder, "Use a separate folder for the F/G preset")
    if args.bake:
        bake(previous, folder, args.assets.resolve(strict=True))
    report = verify(previous, folder, args.occupancy)
    install(folder, scenes(previous, folder), args.check_only)
    if not args.check_only:
        (folder / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
