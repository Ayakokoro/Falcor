"""Bake Mirror Court. Use --reflection-glass for the shared high-resolution glass tower only."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import time

import numpy as np

from avenue_inspect import export_ground, ground_document, read_header
from bake_avenue import BAKER, FILES, ROOT, digest, inspect, model
from export_voxel_instances import read_instances, write_json


SOURCE = ROOT / "Scene/Skyscraper/skyscraper.glb"
OUT = ROOT / "resource/comparison_bakes/Skyscraper/instanced-512-cubic"
WORK = ROOT / "build/skyscraper-512-cubic"
SIDE = 512


def layout(doc, index, side=SIDE):
    mesh = doc["meshes"][index]
    parts = mesh["primitives"]
    if any(p.get("mode", 4) != 4 or "indices" not in p for p in parts):
        raise ValueError("Expected indexed triangles throughout the building")
    positions = [doc["accessors"][p["attributes"]["POSITION"]] for p in parts]
    lo = np.min([a["min"] for a in positions], axis=0)
    hi = np.max([a["max"] for a in positions], axis=0)
    # Same one-percent margin on each side as Avenue. Fit all material groups together.
    pitch = float(np.float32(np.max(hi - lo) * 1.02 / side))
    origin = ((hi + lo - side * pitch) / 2).astype(np.float32)
    if not (pitch > 0 and np.all(origin <= lo) and np.all(hi <= origin + side * pitch)):
        raise ValueError(f"Invalid bounds for mesh {index}")
    return dict(mesh=index, name=mesh["name"], side=side, pitch=pitch, origin=origin.tolist(),
                primitives=len(parts), triangles=sum(doc["accessors"][p["indices"]]["count"] // 3 for p in parts))


def bake(doc, start, settings, index, threads, *, work=WORK, out=OUT):
    side = settings["side"]
    spec = layout(doc, index, side)
    name = f"mesh_{index:03d}"
    local = work / name
    local.mkdir(exist_ok=True)
    final = out / "grids" / (name + ".bin")
    receipt = local / "result.json"
    if receipt.exists() and all(Path(str(final) + ext).is_file() for ext in FILES):
        old = json.loads(receipt.read_text(encoding="utf8"))
        if (old["settings"] == settings and old["spec"] == spec
                and inspect(final, spec)["sha256"] == old["sha256"]):
            print("Reuse", name, flush=True)
            return old
    print("Bake", name, spec["name"], spec["triangles"], flush=True)
    begin = time.monotonic()
    model(doc, start, index, local, source=SOURCE)
    target = local / final.name
    cmd = [BAKER, local / "model.gltf", "-o", target, "--grid-layout",
           *spec["origin"], spec["pitch"], side, side, side, "-l", 3, "-s", 1024,
           "-t", threads, "--clip-backend", "cpu", "--projection-backend", "slang",
           "--visibility-bitmask", "--max-polygons-per-node", 0,
           "--tmp-dir", local / "scratch", "--clean"]
    log = local / "bake.log"
    with log.open("wb") as stream:
        result = subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(f"{name} failed ({result.returncode}), see {log}")
    text = log.read_text(errors="replace")
    if "Voxelization completed" not in text or not re.search(rf"\b{spec['triangles']} total triangles\b", text):
        raise ValueError(f"Check triangle count and bake status in {log}")
    info = inspect(target, spec)
    for ext in FILES:
        os.replace(str(target) + ext, str(final) + ext)
    record = dict(spec=spec, settings=settings, file=final.relative_to(out).as_posix(),
                  seconds=time.monotonic() - begin, **info)
    write_json(receipt, record)
    print(f"Done {name} {record['levels']} {info['bytes']/2**20:.2f} MiB", flush=True)
    return record


def run(threads, reflection_glass=False):
    doc, start, _ = read_header(SOURCE)
    nodes = doc["nodes"]
    if (len(doc["meshes"]) != 5 or len(doc["cameras"]) != 1 or doc.get("animations")
            or sorted(doc["scenes"][doc["scene"]]["nodes"]) != list(range(len(nodes)))
            or not doc["meshes"][4]["name"].startswith("Plaza")
            or any("children" in n for n in nodes)):
        raise ValueError("Expected four static Mirror Court buildings, a plaza and one camera")
    placements = read_instances(SOURCE)
    if sorted(p["prototype"] for p in placements) != list(range(5)):
        raise ValueError("Expected one placement per mesh")
    settings = dict(source_sha256=digest(SOURCE), baker_sha256=digest(BAKER), projection_samples=1024,
                    lods=4, side=1024 if reflection_glass else SIDE, visibility="bitmask", projection="slang", clip="cpu",
                    shaders={p.name: digest(p) for p in (BAKER.parent / "shaders").glob("*.slang")})
    if reflection_glass:
        if "Champagne glass" not in doc["meshes"][1]["name"]:
            raise ValueError("Expected the Champagne glass tower at mesh 1")
        out = OUT.parent / "reflection-glass-1024"
        work = WORK.parent / "skyscraper-reflection-glass-1024"
        (out / "grids").mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        record = bake(doc, start, settings, 1, threads, work=work, out=out)
        write_json(out / "bake-summary.json", record)
        return
    (OUT / "grids").mkdir(parents=True, exist_ok=True)
    WORK.mkdir(exist_ok=True, parents=True)
    ground, segments = ground_document(doc, ground_meshes=[4], scene_name="Mirror Court plaza")
    # Keep the source camera and directional light, with no building triangles.
    ext = "KHR_lights_punctual"
    light, = [n for n in nodes if ext in n.get("extensions", {})]
    ground["scenes"][0]["nodes"].append(len(ground["nodes"]))
    ground["nodes"].append(light)
    ground["extensions"] = {ext: doc["extensions"][ext]}
    ground["extensionsUsed"] = [ext]
    if ext in doc.get("extensionsRequired", []):
        ground["extensionsRequired"] = [ext]
    export_ground(SOURCE, start, ground, segments, WORK / "ground.glb")
    records = [bake(doc, start, settings, i, threads) for i in range(4)]
    if digest(SOURCE) != settings["source_sha256"]:
        raise RuntimeError("GLB changed while baking")
    os.replace(WORK / "ground.glb", OUT / "ground.glb")
    instances = [p for p in placements if p["prototype"] != 4]
    write_json(OUT / "bake-summary.json", dict(source=str(SOURCE), settings=settings, instances=len(instances),
               prototype_count=len(records), ground_mesh=4, grid_bytes=sum(r["bytes"] for r in records),
               meshes=[{k: v for k, v in r.items() if k != "settings"} for r in records]))
    write_json(OUT / "instances.json", dict(prototypes=[dict(file=r["file"]) for r in records],
                                            instances=instances))
    print("Published", OUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--reflection-glass", action="store_true",
                        help="Bake only mesh 1 at 1024 cubed in a separate folder for the reflections view")
    args = parser.parse_args()
    run(args.threads, args.reflection_glass)

