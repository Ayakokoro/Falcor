"""Bake the 64³ Mesh PT transfer cases after building joint_bvh.py.

python -B LargeSceneVoxelization/scripts/transfer_bvh.py cypress greasewood

The extended point format is identical to the Moana experiment. Evaluation
bits 0..3 are -project, -project, -side and -back, normalized from cfg.json.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

repo = Path(__file__).resolve().parents[2]
exe = repo / "captures/moana-joint/bake/build/JointBake.exe"
names = {"cypress": "JapaneseCypress", "greasewood": "Greasewood"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def collect(out, temp):
    """Gather in memory so the on-disk packed and temporary copies never coexist."""
    vmat = out / "cluster.bin.vmat"
    n = int(np.fromfile(vmat, "<u4", count=5)[4])
    records = np.fromfile(vmat, "<u4", count=3*n, offset=80).reshape(-1, 3)
    count = (vmat.stat().st_size - 80 - 12*n) // 44
    dtype = np.dtype([("n", "<f4", 3), ("m", "<u8", 5)])
    point = np.empty((count, 128), dtype=dtype)
    evaluation = np.empty((count, 128), dtype="u1")
    k = 0
    for idx, (start, mask, _) in enumerate(records):
        if start != k:
            raise ValueError("Non-contiguous compact lobe index")
        if not mask:
            continue
        data = (temp / "nodes" / f"{idx}.raw").read_bytes()
        if int.from_bytes(data[:4], "little") != mask:
            raise ValueError(f"Wrong material group in payload {idx}")
        rows = np.frombuffer(data, [("p", dtype, 128), ("e", "u1", 128)], offset=4)
        if len(rows) != int(mask).bit_count():
            raise ValueError(f"Incomplete payload {idx}")
        point[k:k + len(rows)] = rows["p"]
        evaluation[k:k + len(rows)] = rows["e"]
        k += len(rows)
    assert k == count and (evaluation < 16).all()
    assert not ((evaluation ^ (evaluation >> 1)) & 1).any()
    for i in range(0, count, 1024):
        sub = point[i:i+1024]
        assert not (sub["m"][:, :, 1:] & ~sub["m"][:, :, :1]).any()
        assert np.max(np.abs(np.linalg.norm(sub["n"], axis=-1) - 1)) < 1e-5
    return point, evaluation, n


def bake(name):
    model = names[name]
    old = repo / "resource/comparison_bakes/ProjectedAreaVisibility" / model / "64"
    manifest = read(old / "bake.json")
    args = manifest["command"].copy()
    with open(args[1], "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["model_sha256"]
    cfg_path = repo / "build/voxel-area-comparison" / (name + "-64") / "cfg.json"
    angles = read(cfg_path)["angles"]
    lights = -np.array([angles[k] for k in ("project", "project", "side", "back")], dtype=np.float64)
    lights /= np.linalg.norm(lights, axis=1, keepdims=True)
    out = repo / "captures/moana-transfer" / name / "bake"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "verified.json").exists():
        raise FileExistsError(f"Already baked {out}")
    lights.astype("<f4").tofile(out / "lights.f32")
    args[0] = str(exe)
    args[args.index("-o")+1] = str(out / "cluster.bin")
    args[args.index("--projection-backend")+1] = "cpu"
    args += ["--clip-tile-size", "8", "--tile-workers", "4"]
    print("Baking", name, flush=True)
    with TemporaryDirectory(dir=out) as folder:
        temp = Path(folder)
        (temp / "nodes").mkdir()
        shutil.copyfile(out / "lights.f32", temp / "lights.f32")
        args[args.index("--tmp-dir")+1] = str(temp / "scratch")
        (out / "command.json").write_text(json.dumps(args, indent=2))
        start = time.perf_counter()
        with (out / "bake.log").open("wb") as log:
            subprocess.run(args, cwd=repo, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, LSV_JOINT_DIRECTORY=folder, TMP=folder, TEMP=folder))
        elapsed = time.perf_counter() - start
        shutil.copyfile(temp / "directions.f32", out / "directions.f32")
        points, evaluation, n = collect(out, temp)
    ref_grid = np.fromfile(old / (model + ".bin"), "<u4", count=9)
    grid = np.fromfile(out / "cluster.bin", "<u4", count=9)
    np.testing.assert_array_equal(ref_grid, grid)
    points.tofile(out / "samples.bin")
    evaluation.tofile(out / "eval.bin")
    stats = dict(model=model, model_sha256=manifest["model_sha256"], nodes=n, lobes=len(points),
                 samples=int(points.size), bake_seconds=elapsed, identical_grid=True,
                 evaluation_lights=["project", "project", "side", "back"])
    print(stats, flush=True)
    (out / "verified.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        bake(name)
