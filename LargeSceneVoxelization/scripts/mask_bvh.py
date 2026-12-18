"""Run the controlled 16x32 CPU mask experiment from the x64 VS 2022 prompt.

python -B LargeSceneVoxelization/scripts/mask_bvh.py build cypress greasewood moana original

All three variants share the CPU grid and materials. The ordinary .vbm
contains the raster masks; paired.bin and full.bin are headerless VBM1
payloads (16 uint32 masks and a uint32 metadata word in payload order).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
from joint_bvh import repo, build


root = repo / "captures/moana-mask-bvh"
work = root / "cypress/bake/build"
models = ("cypress", "greasewood", "moana", "original")


def read_mask(path, count, header=0):
    assert path.stat().st_size == header + count * 68
    return np.fromfile(path, "<u4", offset=header).reshape(count, 17)


def verify(src, out):
    base = out / "cluster.bin.vbm"
    head = np.fromfile(base, "<u4", count=8)
    assert head[:6].tolist() == [0x314d4256, 1, 48, 68, 4, 32]
    n = int(head[6])
    ref = read_mask(base, n, 48)
    paired = read_mask(out / "paired.bin", n)
    full = read_mask(out / "full.bin", n)
    vmat = np.fromfile(out / "cluster.bin.vmat", "<u4", offset=80, count=3*n).reshape(n, 3)
    np.testing.assert_array_equal(vmat[:, 1], ref[:, 16] & 255)
    np.testing.assert_array_equal(paired[:, 16], ref[:, 16])
    np.testing.assert_array_equal(full[:, 16] & 255, ref[:, 16] & 255)
    np.testing.assert_array_equal(np.fromfile(out / "cluster.bin", "<u4", count=9),
                                  np.fromfile(src / "cluster.bin", "<u4", count=9))
    prev = read_mask(src / "cluster.bin.vbm", n, 48)
    totals = dict(nodes=n, lobes=int(np.bitwise_count(vmat[:, 1]).sum()),
                  paired_metadata_equal=True, identical_grid=True,
                  changed_raster_words_vs_previous_cpu=int((ref != prev).sum()))
    for name, data in (("raster", ref), ("paired", paired), ("full", full)):
        valid = np.bitwise_count(data[:, 16] >> 8)
        assert np.all(valid <= np.bitwise_count(vmat[:, 1]))
        totals[name] = dict(valid_lobes=int(valid.sum()), visible_bits=int(np.bitwise_count(data[:, :16]).sum()))
    totals["raster_to_paired_flips"] = int(np.bitwise_count(ref ^ paired).sum())
    totals["elapsed"] = float((out / "elapsed.txt").read_text())
    print(totals, flush=True)
    (out / "verified.json").write_text(json.dumps(totals, indent=2))


def run(name, *, root=root, work=work, verify=verify):
    if name not in models:
        raise ValueError(name)
    src = repo / ("captures/moana-joint/bake" if name == "original" else f"captures/moana-transfer/{name}/bake")
    out = root / name / "bake"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "verified.json").exists():
        verify(src, out)
        return
    args = json.loads((src / "command.json").read_text(encoding="utf-8-sig"))
    if "--tile-checkpoints" in args:
        i = args.index("--tile-checkpoints")
        del args[i:i+2]
    args[0] = str(work / "MaskBake.exe")
    args[args.index("-o") + 1] = str(out / "cluster.bin")
    args[args.index("--tmp-dir") + 1] = str(out / "scratch")
    temp = out / f"embeds-{os.getpid()}"
    temp.mkdir()
    (out / "command.json").write_text(json.dumps(args, indent=2))
    print("Baking", name, flush=True)
    start = time.perf_counter()
    with (out / "bake.log").open("wb") as log:
        subprocess.run(args, cwd=repo, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, LSV_MASK_BVH_DIR=str(out), TMP=str(temp), TEMP=str(temp)))
    (out / "elapsed.txt").write_text(str(time.perf_counter() - start))
    # The GLB reader extracts embedded images to its own temporary folder.
    for image in temp.glob("vox_embedded_*"):
        if image.is_file() and not image.is_symlink():
            image.unlink()
    if not any(temp.iterdir()):
        temp.rmdir()
    verify(src, out)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "build":
            build(work, "LSV_MASK_BVH", "MaskBake.exe")
        else:
            run(task)
