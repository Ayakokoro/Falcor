"""Bake Falcor prototypes on existing Dyagn grids and place them using a source GLB.

Example:
    python scripts/python/bake_instanced_voxels.py Scene/metropolis/Metropolis.glb ../dyagn/comparison_bakes/Metropolis/per-mesh-max256 resource/comparison_bakes/Metropolis/instanced-max256
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import uuid

import numpy as np

from export_voxel_instances import read_instances, write_json


ROOT = Path(__file__).resolve().parents[2]
SUFFIXES = ("", ".vmat", ".vbm", ".meta")


@lru_cache(maxsize=None)
def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024**2), b""):
            sha.update(chunk)
    return sha.hexdigest()


@contextmanager
def bake_directory(parent):
    # Inherit the parent's permissions so a restricted Windows GPU worker
    # can access the directory created by the Python launcher.
    path = parent/("bake-"+uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        if path.resolve().parent != parent.resolve():
            raise ValueError(f"Unexpected staging directory: {path}")
        shutil.rmtree(path)


def layout_from_agn(path):
    with path.open("rb") as f:
        levels, *axes = struct.unpack("<Q6f3I", f.read(44))
    lo, hi, count = axes[:3], axes[3:6], axes[6:]
    pitches = [(b-a)/n for a, b, n in zip(lo, hi, count)]
    axis = max(range(3), key=lambda i: count[i])
    pitch = float(np.float32(pitches[axis]))
    if levels != 1 or not np.allclose(pitches, pitch, atol=pitch*2e-5, rtol=0):
        raise ValueError(f"Expected a single-level, cubic-voxel AGN: {path}")
    return lo, hi, count, pitch


def read_grid(path, lo, count, pitch):
    with path.open("rb") as f:
        header = f.read(60)
        if struct.unpack_from("<6f3I", header) != (*lo, pitch, pitch, pitch, *count):
            raise ValueError(f"Baked grid header differs from the requested layout: {path}")
        depth, = struct.unpack_from("<I", header, 56)
        levels = struct.unpack(f"<{depth+1}I", f.read(4*(depth+1)))
    sizes = {suffix: Path(str(path)+suffix).stat().st_size for suffix in SUFFIXES}
    payloads, = struct.unpack_from("<Q", header, 40)
    if not payloads or payloads != levels[-1] or sizes[""] != 60+4*len(levels)+12*sum(levels)+176*payloads:
        raise ValueError(f"Invalid single-level voxel payload: {path}")
    with Path(str(path)+".vmat").open("rb") as f:
        mat = struct.unpack("<8I4Q4I", f.read(80))
    with Path(str(path)+".vbm").open("rb") as f:
        mask = struct.unpack("<8I2Q", f.read(48))
    if (mat[:8] != (0x32544d56, 2, 80, 12, payloads, 8, depth, 0) or
        mat[8] != sizes[""] or mat[10] != sizes[".vbm"] or
        mask[:4] != (0x314d4256, 1, 48, 68) or mask[6] != payloads or mask[8:10] != mat[8:10]):
        raise ValueError(f"Invalid material or visibility-mask companion: {path}")
    lobes, remainder = divmod(sizes[".vmat"] - 80 - 12*payloads, 44)
    if not (0 <= lobes <= 8*payloads) or remainder or sizes[".vbm"] != 48 + 68*payloads:
        raise ValueError(f"Inconsistent lobe pool or visibility mask length: {path}")
    return dict(bytes=sum(sizes.values()), file_bytes=sizes, active_voxels=payloads,
                active_lobes=lobes, tree_nodes=sum(levels))


def bake(args):
    source, archive, output = (p.resolve() for p in (args.source, args.archive, args.output))
    exe = args.baker.resolve()
    summary = json.loads((archive/"bake-summary.json").read_text(encoding="utf-8-sig"))
    if digest(source) != summary["source_sha256"]:
        raise ValueError("The original GLB differs from the archived per-mesh bake source")
    meshes = sorted(summary["meshes"], key=lambda m: m["mesh_index"])
    indices = {mesh["mesh_index"]: i for i,mesh in enumerate(meshes)}
    instances = read_instances(source, indices)
    counts = Counter(v["prototype"] for v in instances)
    if any(counts[i] != mesh["instances"] for i,mesh in enumerate(meshes)):
        raise ValueError("Instance counts disagree with the source archive")
    shader_sources = {p.name: digest(p) for p in (ROOT/"LargeSceneVoxelization").glob("*.slang")}
    work = args.work_dir.resolve()
    (output/"grids").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    reports, prototypes = [], []
    for i, mesh in enumerate(meshes):
        key = mesh["key"]
        model = archive/"inputs"/(key+".gltf")
        agn = archive/"grids"/(key+".agn")
        if digest(agn) != mesh["sha256"] or digest(model) != mesh["source_sha256"]:
            raise ValueError(f"Source fingerprint mismatch: {key}")
        lo, hi, shape, pitch = layout_from_agn(agn)
        doc = json.loads(model.read_text(encoding="utf-8-sig"))
        dependencies = {p["uri"]: digest(model.parent/p["uri"]) for items in [doc["buffers"], doc.get("images", [])] for p in items}
        local = work/key
        local.mkdir(exist_ok=True)
        receipt = local/"result.json"
        settings = dict(source=digest(model), inputs=dependencies, agn=digest(agn), baker=digest(exe),
                        shaders=shader_sources, samples=args.samples, threads=args.threads)
        record = json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists() else {}
        dest = output/record.get("file", f"grids/{key}.bin")
        if record.get("settings") == settings and all(Path(str(dest)+s).is_file() and digest(Path(str(dest)+s)) ==
                                                     record["sha256"][s] for s in SUFFIXES):
            record.update(read_grid(dest, lo, shape, pitch))
            prototypes.append(dict(file=dest.relative_to(output).as_posix()))
            reports.append(record)
            continue
        # Publish each complete immutable set before the manifest refers to it.
        # A re-bake with new settings leaves existing instance manifests usable.
        with bake_directory(output/"grids") as tmp:
            staged = tmp/dest.name
            cmd = [str(exe), str(model), "-o", str(staged), "--grid-layout", *map(str, [*lo,pitch,*shape]),
                   "-l", "0", "-s", str(args.samples), "-t", str(args.threads), "--clip-backend", "cpu",
                   "--projection-backend", "slang", "--tmp-dir", str(tmp/"scratch"), "--clean"]
            start = time.perf_counter()
            with (local/"bake.log").open("wb") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            seconds = time.perf_counter()-start
            measures = read_grid(staged, lo, shape, pitch)
            file_hashes = {s: digest(Path(str(staged)+s)) for s in SUFFIXES}
            asset_hash = hashlib.sha256("".join(file_hashes.values()).encode("ascii")).hexdigest()[:32]
            asset_dir = output/"grids"/(key+"-"+asset_hash)
            dest = asset_dir/(key+".bin")
            ready = tmp/"ready"
            ready.mkdir()
            for suffix in SUFFIXES:
                os.replace(str(staged)+suffix, ready/(dest.name+suffix))
            try:
                ready.rename(asset_dir)
            except OSError:
                if not asset_dir.is_dir() or any(digest(Path(str(dest)+s)) != file_hashes[s] for s in SUFFIXES):
                    raise
            file = dest.relative_to(output).as_posix()
            prototypes.append(dict(file=file))
            record = dict(key=key, mesh_index=mesh["mesh_index"], instances=counts[i], shape=shape,
                          file=file, grid_min=lo, dyagn_grid_max=hi, pitch=pitch, seconds=seconds, **measures,
                          settings=settings, sha256=file_hashes)
            write_json(receipt, record)
            reports.append(record)
            print(f"{i+1}/{len(meshes)} {key}: {shape}, {measures['active_voxels']} voxels, {seconds:.2f} s", flush=True)
    write_json(output/"instances.json", dict(prototypes=prototypes, instances=instances))
    write_json(output/"bake-summary.json", dict(source=str(source), source_sha256=digest(source),
               manifest_sha256=digest(output/"instances.json"), prototypes=len(prototypes), instances=len(instances),
               grid_bytes=sum(r["bytes"] for r in reports), process_seconds=sum(r["seconds"] for r in reports),
               meshes=reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original GLB with its active scene and node transforms")
    parser.add_argument("archive", type=Path, help="Per-mesh Dyagn bake with grids/, inputs/ and bake-summary.json")
    parser.add_argument("output", type=Path, help="Falcor grid and instance manifest output directory")
    parser.add_argument("--work-dir", type=Path, default=ROOT/"build/voxel-instance-bake")
    parser.add_argument("--baker", type=Path, default=ROOT/"LargeSceneVoxelization/build/Release/LargeSceneVoxelization.exe")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=16)
    bake(parser.parse_args())
