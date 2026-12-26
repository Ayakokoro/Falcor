"""Build isDunesB plants in local coordinates and reuse the PBRT world placements.

Run from the Falcor checkout. Existing confirmed prototypes are reusable.
The scene manifests are only published by a complete batch.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
BAKER = ROOT / "LargeSceneVoxelization/build/Release/LargeSceneVoxelization.exe"
BAKES = Path(os.getenv("MOANA_GRIDS", Path.home() / "MoanaVoxelBakes"))
ASSETS = Path(os.getenv("MOANA_PBRT", BAKES / "island/island/pbrt-v4"))
DUNES = ASSETS / "isDunesB"
WORK = ROOT / "build/moana-dunes-instances"
OUT = ROOT / "resource/comparison_bakes/Moana/isDunesB-instances"
SIDE = {"xgTreeFill": 128, "xgTreeSkyLine": 256, "xgTreeSpecific": 256, "xgPandanus": 128, "xgRoots": 32}
COUNTS = {"xgTreeFill": 679, "xgTreeSkyLine": 41, "xgTreeSpecific": 3, "xgPandanus": 192, "xgRoots": 2224}
LEAF = "archivebaycedar0001_mod"
FILES = ("", ".meta", ".vmat", ".vbm")


def active(path):
    return re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8-sig"))


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plans():
    # The only transform above the five XGen groups in this asset is identity.
    entry = active(DUNES / "isDunesB.pbrt")
    assert list(map(float, re.findall(r'Transform\s*\[([^]]+)\]', entry)[0].split())) == [
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    assert set(re.findall(r'Include "isDunesB/(xg\w+)/', entry)) == set(COUNTS)
    lib = active(DUNES / "objects.pbrt")
    definitions = dict(re.findall(r'ObjectBegin\s+"([^"]+)"\s+Include\s+"([^"]+)"\s+ObjectEnd', lib))
    sources = {}
    # The bare Imports in the library define their own ObjectBegin.
    for rel in re.findall(r'Import\s+"([^"]+)"', lib):
        with (ASSETS / rel).open("rb") as f:
            obj = re.search(rb'(?m)^\s*ObjectBegin\s+"([^"]+)"', f.read(32768))[1].decode()
        assert obj not in sources
        sources[obj] = rel
    assert len(sources) == 6
    leaf_lib = active(ASSETS / "isBayCedarA1/objects.pbrt")
    leaf = re.search(r'ObjectBegin\s+"' + LEAF + r'"\s+Include\s+"[^"]+"\s+ObjectEnd', leaf_lib)[0]
    result = {}
    for group, count in COUNTS.items():
        src = active(DUNES / group / ("isDunesB_" + group + ".pbrt"))
        matches = re.findall(r'AttributeBegin\s+ConcatTransform\s*\[([^]]+)\]\s+ObjectInstance\s+"([^"]+)"'
                             r'(?:\s+Import\s+"([^"]+)")?\s+AttributeEnd', src)
        assert len(matches) == src.count("ObjectInstance") == count, group
        for values, name, extras in matches:
            transform = list(map(float, values.split()))
            assert len(transform) == 16 and all(map(math.isfinite, transform)) and transform[3::4] == [0, 0, 0, 1]
            assert bool(extras) == (group == "xgTreeFill")
            prototype = result.get(name)
            if prototype is None:
                source = 'WorldBegin\nInclude "materials.pbrt"\n'
                if extras:
                    source += leaf + "\n"
                if name in sources:
                    source += f'AttributeBegin\nImport "{sources[name]}"\nAttributeEnd\n'
                else:
                    source += f'ObjectBegin "{name}"\nInclude "{definitions[name]}"\nObjectEnd\n'
                source += f'ObjectInstance "{name}"\n'
                if extras:
                    # XGen attaches the leaf cluster to the same parent transform
                    # as the trunk. Bake the pair in local space exactly once.
                    source += f'Import "{extras}"\n'
                prototype = result[name] = dict(name=name, side=SIDE[group], source=source,
                                                extras=extras, placements=[])
            assert extras == prototype["extras"]
            assert prototype["side"] == SIDE[group]
            prototype["placements"].append(dict(group=group, transform=transform))
    assert len(result) == 21 and sum(len(x["placements"]) for x in result.values()) == 3139
    return result


def inspect(base, side):
    sizes = {s: Path(str(base) + s).stat().st_size for s in FILES}
    with base.open("rb") as f:
        h = struct.unpack("<6f3I4xQ3I", f.read(60))
        assert h[6:9] == (side,)*3 and 2**h[-1] == side and h[3] > 0
        counts = struct.unpack(f"<{h[-1]+1}I", f.read(4*(h[-1]+1)))
        assert min(counts)>0 and sum(counts[-4:]) == h[9]
        assert sizes[""] == f.tell()+12*sum(counts)+176*h[9]
    with Path(str(base)+".vmat").open("rb") as f:
        mat = struct.unpack("<8I4Q4I",f.read(80))
    with Path(str(base)+".vbm").open("rb") as f:
        mask = struct.unpack("<8I2Q",f.read(48))
    assert mat[4:8] == (h[9],8,h[-1],3) and mat[8] == sizes[""] and mat[10] == sizes[".vbm"]
    assert mask[6] == h[9] and mask[8:10] == mat[8:10] and sizes[".vbm"] == 48 + 68*h[9]
    return dict(bytes=sum(sizes.values()), pitch=h[3], origin=h[:3], levels=counts[-4:][::-1],
                sha256={s:sha(Path(str(base)+s)) for s in FILES})


def publish_grid(tmp, dest, hashes):
    """Stage on the grid volume before replacing files, even through a junction."""
    def replace_files(base):
        for suffix in FILES:
            os.replace(str(base) + suffix, str(dest) + suffix)

    if tmp.stat().st_dev == dest.parent.stat().st_dev:
        replace_files(tmp)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".stage-") as folder:
        staged = Path(folder) / dest.name
        for suffix in FILES:
            copy = Path(str(staged) + suffix)
            shutil.copyfile(str(tmp) + suffix, copy)
            if sha(copy) != hashes[suffix]:
                raise OSError(f"Failed to verify staged grid file {copy}")
        replace_files(staged)
    for suffix in FILES:
        Path(str(tmp) + suffix).unlink()


def bake(plan, args, *, work=WORK, out=OUT, tile_size=None):
    name, side = plan["name"], plan["side"]
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    source = d / "local.pbrt"
    receipt = d / "result.json"
    dest = out / "grids" / (name + ".bin")
    tmp = d / dest.name
    log = d / "bake.log"
    cmd = list(map(str, [BAKER, source, "--pbrt-root", ASSETS, "--pbrt-diffuse-fallback", "-r", side,
                         "-s", 1024, "-l", 3, "-t", args.threads, "--clip-backend", "cpu",
                         "--projection-backend", "slang", "--visibility-bitmask", "--max-polygons-per-node", 0,
                         "--tmp-dir", d / "scratch", "--clean", "-o", tmp]))
    if tile_size:
        cmd.extend(["--clip-tile-size", str(tile_size)])
    key = dict(source=plan["source"], command=cmd, baker=sha(BAKER))
    if receipt.exists() and receipt.stat().st_mtime_ns >= args.last_input:
        old = json.loads(receipt.read_text())
        if old["key"] == key and all(Path(str(dest)+s).exists() for s in FILES):
            if inspect(dest, side)["sha256"] == old["sha256"]:
                print("Reuse", name, flush=True)
                return old
    if shutil.disk_usage(work).free < 4*1024**3:
        raise OSError("Less than 4 GiB free on the bake volume")
    source.write_text(plan["source"], encoding="utf-8")
    print("Start", name, side, flush=True)
    t = time.perf_counter()
    with log.open("wb") as output:
        result = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(f"{name} returned {result.returncode}, see {log}")
    metrics = inspect(tmp, side)
    publish_grid(tmp, dest, metrics["sha256"])
    data = dict(name=name, file=dest.relative_to(out).as_posix(), key=key,
                seconds=time.perf_counter()-t, side=side, **metrics)
    save(receipt, data)
    print(f"Done {name} {data['levels']} {data['bytes']/2**20:.2f} MiB {data['seconds']:.2f}s", flush=True)
    return data


def publish(items, data):
    # Publish independent copies. Resolve PBRT paths after the asset relocation.
    original = json.loads((BAKES/"full-island/scene-full.json").read_text(encoding="utf-8-sig"))
    old = original["prototypes"]
    index, = [i for i, rec in enumerate(old) if Path(rec["file"]).name == "isDunesBVegetation.bin"]
    assert [v for v in original["instances"] if v["prototype"] == index] == [{"prototype":index}]
    for v in original["coast"]:
        path = Path(v["file"])
        if not path.is_file():
            path = ASSETS / path.parent.name / path.name
        v["file"] = path.resolve(strict=True).as_posix()
    soil, = [v for v in original["coast"] if Path(v["file"]).name == "dunes-terrain.ply"]
    with Path(soil["file"]).open("rb") as f:
        assert b"element face 38642" in f.read(1024)
    ocean = (ASSETS / "osOcean").resolve(strict=True)
    assert all((ocean / f"osOcean_geometry_{i:05}.ply").is_file() for i in [1, 2])
    original["ocean"]["directory"] = ocean.as_posix()
    vegetation = dict(prototypes=[], instances=[])
    summary = []
    for i, d in enumerate(data):
        name = d["name"]
        plant = items[name]
        log = (WORK / name / "bake.log").read_text(errors="replace")
        triangles = int(re.search(r"(\d+) total triangles", log)[1])
        assert f"levels: 4, triangles processed: {triangles}" in log
        vegetation["prototypes"].append(dict(file=d["file"]))
        for placement in plant["placements"]:
            vegetation["instances"].append(dict(prototype=i, transform=placement["transform"]))
        summary.append(dict(id=i, placements=len(plant["placements"]), triangles=triangles,
                            **{k:v for k,v in d.items() if k!="key"}))
    n = len(vegetation["instances"])
    assert n == len(set(tuple(v["transform"]) for v in vegetation["instances"])) == 3139
    expanded = sum(x["placements"] * x["triangles"] for x in summary)
    assert expanded == 8158167552, expanded
    standalone = dict(**vegetation, ocean=original["ocean"], coast=[soil])
    # Preserve the IDs of all other subscenes to compare first-hit diagnostics.
    prototypes = list(old)
    prototypes[index] = vegetation["prototypes"][0]
    prototypes.extend(vegetation["prototypes"][1:])
    ids = [index] + list(range(len(old),len(prototypes)))
    placements = [v for v in original["instances"] if v["prototype"] != index]
    placements.extend(dict(v, prototype=ids[v["prototype"]]) for v in vegetation["instances"])
    full = dict(original, prototypes=prototypes, instances=placements)
    assert not any(Path(t["file"]).name in ("isDunesB.bin", "isDunesBVegetation.bin") for t in prototypes)
    for t in prototypes:
        path = OUT / t["file"]
        for suffix in ["", ".meta", ".vmat"]:
            if not Path(str(path)+suffix).is_file():
                raise FileNotFoundError(str(path)+suffix)
    for item,pid in zip(summary, ids):
        item["fullSceneID"] = pid
    report = dict(assetRoot=str(ASSETS), lods=4, projectionSamples=1024, placements=n,
                  prototypeTriangles=sum(x["triangles"] for x in summary), placedTriangles=expanded,
                  gridBytes=sum(d["bytes"] for d in summary), prototypes=summary)
    save(OUT/"instances.json", vegetation)
    save(OUT/"scene-dunes.json", standalone)
    save(OUT/"scene-m1.json", full)
    locked = [dict(t, maxLODLevel=0) if i in ids else t for i, t in enumerate(prototypes)]
    save(OUT/"scene-m1-lod0.json", dict(full, prototypes=locked))
    save(OUT/"bake-summary.json", report)
    print(f"{len(summary)} prototypes, {n} placements, {report['gridBytes']/2**20:.2f} MiB, "
          f"{report['prototypeTriangles']:,} triangles, {expanded:,} expanded")
    print(f"Full island: {len(prototypes)} prototypes, {len(placements)} placements. {OUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Bake selected names without publishing manifests")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    # Invalidate cached fits if any referenced geometry, material or shader is newer.
    assets = [ASSETS / "materials.pbrt"]
    for folder in (DUNES, ASSETS / "isBayCedarA1", BAKER.parent / "shaders"):
        assets.extend(p for p in folder.rglob("*") if p.suffix.lower() in (".ply", ".pbrt", ".slang"))
    args.last_input = max(p.stat().st_mtime_ns for p in assets)
    items = plans()
    tasks = [items[o] for o in args.only] if args.only else list(items.values())
    assert len({x["name"] for x in tasks}) == len(tasks)
    (OUT/"grids").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        data = list(pool.map(lambda item:bake(item, args), tasks))
    if not args.only:
        publish(items, data)


if __name__ == "__main__":
    main()
