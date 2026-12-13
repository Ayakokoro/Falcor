"""Check the four LODs at the two M1 block boundaries, then publish a separate Mogwai scene."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import numpy as np

from bake_refined import blocks, corner, inspect_grid, root, src
from cut_coarse import check_tree, cut


def spatial_levels(path):
    with path.open("rb") as f:
        header = f.read(60)
        depth = struct.unpack_from("<I", header, 56)[0]
        counts = struct.unpack(f"<{depth+1}I", f.read(4*(depth+1)))
        tree = np.fromfile(f, dtype="<u4", count=3*sum(counts)).reshape(-1, 3)
    meta = dict(x.split("=",1) for x in Path(str(path)+".meta").read_text().splitlines())
    assert meta["generatedLodLevels"] == "3" and int(meta["maxDepth"]) == depth
    assert int(meta["binarySize"]) == path.stat().st_size
    check_tree(tree, counts, depth-3)
    return header[:36], counts, tree


def subtree_counts(counts, tree, index, matching_tree=None, splits=4):
    # The descendants occupy a contiguous BFS range at every deeper level.
    i = 0
    for shift in range(splits-1,-1,-1):
        bit = 1 << sum(((coord>>shift)&1)<<k for k,coord in enumerate(index))
        base, mask = map(int,tree[i,:2])
        if not mask & bit:
            return [0]*(len(counts)-splits)
        i = base + (mask & (bit-1)).bit_count()
    n = 1
    result=[n]
    dst = 0
    for _ in range(splits+1,len(counts)):
        if matching_tree is not None:
            if not np.array_equal(tree[i:i+n,1], matching_tree[dst:dst+n,1]):
                raise ValueError(f"Occupied cells differ at the shared LOD in block {index}")
            dst += n
        start = int(tree[i,0])
        end, mask = map(int,tree[i+n-1,:2])
        n = end + mask.bit_count() - start
        result.append(n)
        i = start
    return result


def prepare_corner(out):
    # The input already excludes A and B. Remove C, D, E in one pass.
    original = root / "refined/M1-AB/coarse/isMountainB.bin"
    coarse = out / "coarse/isMountainB.bin"
    boxes = []
    for divisions,index in corner.values():
        width = 1024 // divisions
        low = tuple(k*width for k in index)
        boxes.append((low, tuple(x+width for x in low)))
    if not coarse.with_suffix(".bin.meta").exists():
        cut(original, coarse, *boxes[0], additional_boxes=boxes[1:])
    header, counts, tree = spatial_levels(original)
    header2, remaining, reduced = spatial_levels(coarse)
    assert header == header2 and len(counts) == len(remaining) == 11
    removed = np.array(counts) - np.array(remaining)
    expected = np.zeros_like(removed)
    for name, (divisions,index) in corner.items():
        fine = out / name / f"mountainB-{name}.bin"
        report = inspect_grid(fine,index,divisions)
        _, new_counts, fine_tree = spatial_levels(fine)
        splits = divisions.bit_length()-1
        before = subtree_counts(counts,tree,index,fine_tree,splits)
        assert before[-1] and not any(subtree_counts(remaining,reduced,index,splits=splits))
        assert np.array_equal(before,new_counts[:len(before)])
        expected[splits:] += before
        print(name,report)
    # Empty structural ancestors can also be pruned above the four stored levels.
    assert np.array_equal(removed[-4:],expected[-4:])
    print("Checked all four stored levels", removed[-4:])


def prepare(out):
    original = src / "isMountainB.bin"
    coarse = out / "coarse/isMountainB.bin"
    scene = json.loads((root / "hybrid/scene-hybrid.json").read_text(encoding="utf-8-sig"))
    assert len(scene["prototypes"]) == 19 and Path(scene["prototypes"][1]["file"]).samefile(original)
    assert scene["instances"] == [dict(prototype=i) for i in range(19)]
    assert scene["ocean"]["eta"] == 1.1
    scene["prototypes"][1]["file"] = coarse.as_posix()
    header, counts, tree = spatial_levels(original)
    header2, remaining, reduced = spatial_levels(coarse)
    assert header == header2 and len(counts) == len(remaining) == 11
    removed = np.array(counts[4:]) - np.array(remaining[4:])
    expected = np.zeros_like(removed)
    for name, index in blocks.items():
        fine = out / name / f"mountainB-{name}.bin"
        report = inspect_grid(fine,index)
        _, new_counts, fine_tree = spatial_levels(fine)
        before = subtree_counts(counts,tree,index,fine_tree)
        assert before[-1] and not any(subtree_counts(remaining,reduced,index))
        assert np.array_equal(before,new_counts[:len(before)])
        expected += before
        print(name,report)
        scene["instances"].append(dict(prototype=len(scene["prototypes"])))
        scene["prototypes"].append(dict(file=fine.as_posix()))
    assert np.array_equal(removed, expected)
    for item in scene["prototypes"]:
        for suffix in ("",".meta",".vmat"):
            Path(item["file"]+suffix).resolve(strict=True)
    folder = Path(__file__).resolve().parent
    shutil.copyfile(folder/"open_hybrid.py",out/"open_hybrid.py")
    shutil.copyfile(folder/"open_forest.py",out/"open_refined.py")
    manifest=out/"scene-refined.json"
    manifest.write_text(json.dumps(scene,indent=2)+"\n",encoding="utf8")
    print(manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--corner", action="store_true")
    args=parser.parse_args()
    if args.corner:
        prepare_corner((args.out or root/"refined/M1-corner").resolve(strict=True))
    else:
        prepare((args.out or root/"refined/M1-AB").resolve(strict=True))
