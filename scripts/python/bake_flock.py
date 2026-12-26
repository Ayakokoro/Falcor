"""Bake Flock's shared GLB meshes with the existing CPU clip / Slang projection path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from avenue_inspect import read_header, export_ground
from bake_avenue import BAKER, FILES, digest, inspect, model
from export_voxel_instances import read_instances, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Scene/Flock/Flock-100M.glb"
OUT = ROOT / "resource/comparison_bakes/Flock-100M"
WORK = ROOT / "build/flock-100m/bake"
# Mesh 0 is the triangle hill. Larger world-space vegetation grids cover
# much more ground than each of the instanced birds.
SIDES = [0, 512, 128, 128, 128, 256, 256, 128, 256, 256, 128, 128, 128,
         256, 128, 256, 512, 256, 128, 512, 256]


def layout(doc, i):
    mesh = doc["meshes"][i]
    positions = [doc["accessors"][p["attributes"]["POSITION"]] for p in mesh["primitives"]]
    lo = np.min([v["min"] for v in positions], axis=0)
    hi = np.max([v["max"] for v in positions], axis=0)
    side = SIDES[i]
    pitch = float(np.float32((hi-lo).max()*1.02/side))
    origin = np.array((lo+hi-side*pitch)/2, dtype="f").tolist()
    return dict(mesh=i, name=mesh["name"], origin=origin, pitch=pitch, side=side,
                triangles=sum(doc["accessors"][p["indices"]]["count"]//3 for p in mesh["primitives"]))


def write_hill(doc, start):
    # Hill has one constant PBR material, no images or camera.
    src, = doc["meshes"][0]["primitives"]
    node, = [n for n in doc["nodes"] if n.get("mesh") == 0]
    ground = dict(asset=doc["asset"], scene=0, scenes=[dict(nodes=[0])], nodes=[node],
                  materials=[doc["materials"][src["material"]]],
                  accessors=[], bufferViews=[])
    segments = []
    def remap(i):
        old = doc["accessors"][i]
        view = doc["bufferViews"][old["bufferView"]]
        start = sum(size for _, size in segments)
        segments.append((view["byteOffset"], view["byteLength"]))
        ground["accessors"].append(dict(old, bufferView=len(ground["bufferViews"])))
        ground["bufferViews"].append(dict(view, byteOffset=start))
        return len(segments)-1
    primitive = dict(indices=remap(src["indices"]), material=0,
                     attributes={k: remap(v) for k, v in src["attributes"].items()})
    ground["meshes"] = [dict(name="Hill", primitives=[primitive])]
    ground["buffers"] = [dict(byteLength=sum(size for _, size in segments))]
    export_ground(SOURCE, start, ground, segments, WORK/"ground.glb")
    os.replace(WORK/"ground.glb", OUT/"ground.glb")


def run(args):
    doc, start, _ = read_header(SOURCE)
    if len(doc["meshes"]) != len(SIDES) or doc["meshes"][0]["name"] != "Hill":
        raise ValueError("Expected the Flock export from export_flock.py")
    inst = read_instances(SOURCE)
    assert {r["prototype"] for r in inst} == set(range(len(SIDES)))
    assert sum(doc["meshes"][p["prototype"]]["extras"]["strands"] for p in inst) == 107672244
    doc.update(samplers=[])  # All material parameters are constants.
    WORK.mkdir(parents=True, exist_ok=True)
    (OUT/"grids").mkdir(parents=True, exist_ok=True)
    write_hill(doc, start)
    settings = dict(source=digest(SOURCE), baker=digest(BAKER), projection_samples=1024, levels=4,
                    clip="cpu", projection="slang", visibility="bitmask")
    plans = {i: layout(doc, i) for i in range(1, len(SIDES))}
    write_json(WORK/"plan.json", dict(settings=settings, grids=plans))

    def bake(i):
        spec = plans[i]
        label = f"mesh_{i:02d}"
        grid = OUT/"grids"/(label+".bin")
        receipt = WORK/(label+".json")
        if receipt.is_file():
            record = json.loads(receipt.read_bytes())
            if record["settings"] == settings and record["layout"] == spec and all(
                    Path(str(grid)+s).is_file() and digest(Path(str(grid)+s)) == record["sha256"][s] for s in FILES):
                print("Reuse", i, flush=True)
                return record
        print("Start", i, spec["name"], spec["side"], spec["triangles"], flush=True)
        begin = time.monotonic()
        log = WORK/(label+".log")
        with tempfile.TemporaryDirectory(prefix="flock-"+label+"-", dir=args.scratch) as tmp:
            folder = Path(tmp)
            model(doc, start, i, folder, source=SOURCE)
            cmd = [BAKER, folder/"model.gltf", "-o", grid, "--grid-layout", *spec["origin"],
                   spec["pitch"], *([spec["side"]]*3), "-s", 1024, "-l", 3, "-t", args.threads,
                   "--clip-backend", "cpu", "--projection-backend", "slang",
                   "--visibility-bitmask", "--max-polygons-per-node", 0,
                   "--tmp-dir", folder/"scratch", "--clean"]
            with log.open("wb") as fp:
                result = subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode or "Voxelization completed" not in log.read_text(errors="replace"):
                raise RuntimeError(f"Bake failed ({result.returncode}), see {log}")
            metrics = inspect(grid, spec)
        record = dict(layout=spec, file=grid.relative_to(OUT).as_posix(), settings=settings,
                      seconds=time.monotonic()-begin, **metrics)
        write_json(receipt, record)
        print(f"Done {i} {record['levels']} {record['bytes']/2**20:.1f} MiB {record['seconds']:.1f}s", flush=True)
        return record

    order = args.only or [7, 6, 5, 8, 9, 10, 11, 12, 13, 14, 2, 3, 4, 15, 17, 18, 16, 19, 20, 1]
    records = {}
    for i in order:
        records[i] = bake(i)
        indices = sorted(records)
        ids = {mesh: j for j, mesh in enumerate(indices)}
        placements = [dict(p, prototype=ids[p["prototype"]]) for p in inst if p["prototype"] in ids]
        manifest = dict(prototypes=[dict(file=records[k]["file"]) for k in indices], instances=placements)
        if not args.only:
            write_json(OUT/"progress.json", manifest)
    if set(records) == set(plans):
        assert len(placements) == len(inst)-1
        write_json(OUT/"bake-summary.json", dict(settings=settings, source=str(SOURCE), instances=len(placements),
            triangles=doc["extras"]["triangles"], placedTriangles=doc["extras"]["placedTriangles"],
            grid_bytes=sum(rec["bytes"] for rec in records.values()), meshes=[records[i] for i in sorted(records)]))
        write_json(OUT/"scene.json", manifest)
        print("Published", OUT/"scene.json", len(placements), "placements", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--only", type=int, nargs="+", choices=range(1, len(SIDES)))
    parser.add_argument("--scratch", type=Path, help="Parent of per-mesh temporary directories")
    run(parser.parse_args())
