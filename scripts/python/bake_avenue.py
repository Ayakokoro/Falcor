"""Bake the building meshes of the 94-mesh Glass Avenue GLB, once per mesh.

Run from the checkout with python -B scripts/python/bake_avenue.py
Re-running checks completed prototypes before resuming. Only the full batch
publishes instances.json. Ground geometry stays separate in ground.glb.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
import uuid

import numpy as np
from avenue_inspect import GROUND as EXCLUDE, inspect as export_scene_parts
from export_voxel_instances import read_instances, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Scene/Avenue/Avenue.glb"
BAKER = ROOT / "LargeSceneVoxelization/build/Release/LargeSceneVoxelization.exe"
OUT = ROOT / "resource/comparison_bakes/Avenue/objects-max256-to32"
WORK = ROOT / "build/avenue-glass-bake"
FILES = ["", ".meta", ".vmat", ".vbm"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def load():
    with SOURCE.open("rb") as f:
        magic, version, size, n, chunk = struct.unpack("<4sIII4s",f.read(20))
        assert (magic,version,size,chunk) == (b"glTF",2,SOURCE.stat().st_size,b"JSON")
        doc=json.loads(f.read(n))
        length, kind=struct.unpack("<I4s",f.read(8))
        start=f.tell()
        assert kind==b"BIN\0" and start+length==size and len(doc["buffers"])==1
    assert len(doc["meshes"])==94 and all(doc["meshes"][i]["name"]==name for i,name in EXCLUDE.items())
    instances=[v for v in read_instances(SOURCE) if v["prototype"] not in EXCLUDE]
    assert len(instances)==1804 and {v["prototype"] for v in instances}==set(range(90))
    return doc,start,instances


def layout(doc, instances):
    scales=defaultdict(list)
    for v in instances:
        mat=np.array(v["transform"]).reshape((4,4),order="F")[:3,:3]
        scales[v["prototype"]].append(float(np.linalg.norm(mat,axis=0).max()))
    plans=[]
    for index in range(90):
        mesh=doc["meshes"][index]
        prims=mesh["primitives"]
        assert all(p.get("mode",4)==4 for p in prims)
        a=[doc["accessors"][p["attributes"]["POSITION"]] for p in prims]
        lo=np.min([v["min"] for v in a],axis=0)
        hi=np.max([v["max"] for v in a],axis=0)
        scale=max(scales[index])
        # One world unit at the largest placement. Leave a 1% margin per side
        # and cap the sparse octree root at 256 cells, including for towers.
        extent=float((hi-lo).max())*1.02
        pitch=float(np.float32(max(1/scale,extent/256)))
        side=2**max(4,min(8,math.ceil(math.log2(extent*scale))))
        origin=((lo+hi-pitch*side)*.5).astype(np.float32).tolist()
        assert np.all(lo>=origin) and np.all(hi<=np.array(origin)+side*pitch)
        plans.append(dict(mesh=index,name=mesh["name"],instances=len(scales[index]),
                          triangles=sum(doc["accessors"][p["indices"]]["count"]//3 for p in prims),
                          max_scale=scale,side=side,pitch=pitch,origin=origin))
    return plans


def model(doc, start, index, folder, *, source=SOURCE):
    """Compact an individual mesh, keeping its local coordinates and PBR data."""
    mesh=copy.deepcopy(doc["meshes"][index])
    out=dict(asset={"version":"2.0"},scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],
             meshes=[mesh],buffers=[],bufferViews=[],accessors=[],materials=[],textures=[],
             samplers=doc["samplers"],images=[])
    used={}
    def remap(table, old, convert):
        key=(table,old)
        if key not in used:
            value=copy.deepcopy(doc[table][old])
            convert(value)
            used[key]=len(out[table])
            out[table].append(value)
        return used[key]
    with source.open("rb") as src, (folder/"model.bin").open("wb") as dst:
        def read_view(view):
            assert view["buffer"]==0
            src.seek(start+view.get("byteOffset",0))
            buf=src.read(view["byteLength"])
            assert len(buf)==view["byteLength"]
            return buf
        def view(v):
            data=read_view(v)
            dst.write(bytes(-dst.tell()%4))
            v["byteOffset"]=dst.tell()
            dst.write(data)
        def accessor(a):
            assert "sparse" not in a
            a["bufferView"]=remap("bufferViews",a["bufferView"],view)
        def texture(t):
            original=t["source"]
            def image(img):
                path=folder/("tex_%03d.%s"%(original,{"image/jpeg":"jpg","image/png":"png"}[img["mimeType"]]))
                path.write_bytes(read_view(doc["bufferViews"][img.pop("bufferView")]))
                img["uri"]=path.name
            t["source"]=remap("images",original,image)
        def material(m):
            def walk(v):
                for k,x in v.items():
                    if k.endswith("Texture") and isinstance(x,dict):
                        assert x.get("texCoord",0)==0 and "extensions" not in x
                        x["index"]=remap("textures",x["index"],texture)
                    elif isinstance(x,dict):
                        walk(x)
            walk(m)
        for q in mesh["primitives"]:
            q["material"]=remap("materials",q["material"],material)
            q["indices"]=remap("accessors",q["indices"],accessor)
            q["attributes"]={k:remap("accessors",a,accessor) for k,a in q["attributes"].items()
                             if k in ("POSITION","NORMAL","TEXCOORD_0","COLOR_0","TANGENT")}
        out["buffers"]=[dict(uri="model.bin",byteLength=dst.tell())]
    extensions=sorted({k for m in out["materials"] for k in m.get("extensions",{})})
    if extensions:
        out["extensionsUsed"]=extensions
    write_json(folder/"model.gltf",out)


def inspect(base, spec):
    sizes={ext:Path(str(base)+ext).stat().st_size for ext in FILES}
    with base.open("rb") as f:
        header=f.read(60)
        depth,=struct.unpack_from("<I",header,56)
        assert 2**depth==spec["side"]
        counts=struct.unpack(f"<{depth+1}I",f.read((depth+1)*4))
        voxels,=struct.unpack_from("<Q",header,40)
        assert tuple(struct.unpack_from("<6f3I",header))==(*spec["origin"],*[spec["pitch"]]*3,*[spec["side"]]*3)
        assert voxels==sum(counts[-4:]) and min(counts[-4:])>0
        assert sizes[""]==60+4*(depth+1)+12*sum(counts)+176*voxels
    with Path(str(base)+".vmat").open("rb") as f:
        mat=struct.unpack("<8I4Q4I",f.read(80))
    with Path(str(base)+".vbm").open("rb") as f:
        mask=struct.unpack("<8I2Q",f.read(48))
    assert mat[4:8]==(voxels,8,depth,3) and mat[8]==sizes[""] and mat[10]==sizes[".vbm"]
    assert mask[6]==voxels and mask[8:10]==mat[8:10] and sizes[".vbm"]==48+68*voxels
    return dict(levels=list(reversed(counts[-4:])),bytes=sum(sizes.values()),
                sha256={s:digest(Path(str(base)+s)) for s in FILES})


def run(args):
    doc,start,instances=load()
    plans=layout(doc,instances)
    print("Cubic resolutions:",dict(Counter(p["side"] for p in plans)),flush=True)
    grids=OUT/"grids"
    grids.mkdir(parents=True,exist_ok=True)
    WORK.mkdir(parents=True,exist_ok=True)
    source_hash=digest(SOURCE)
    settings=dict(source_sha256=source_hash, baker_sha256=digest(BAKER),spp=1024,lods=4,
                  projection="slang",clip="cpu",shaders={p.name:digest(p) for p in (BAKER.parent/"shaders").glob("*.slang")})
    write_json(WORK/"plan.json",dict(settings=settings,prototypes=plans))
    def bake(i):
        spec=plans[i]
        name=f"object_{i:03d}"
        local=WORK/name
        local.mkdir(exist_ok=True)
        receipt=local/"result.json"
        dest=grids/(name+".bin")
        if receipt.is_file():
            record=json.loads(receipt.read_text(encoding="utf8"))
            if record["settings"]==settings and record["spec"]==spec and all(Path(str(dest)+s).is_file() for s in FILES):
                if inspect(dest,spec)["sha256"]==record["sha256"]:
                    print(f"Reused {name}",flush=True)
                    return record
        if shutil.disk_usage(OUT).free < 4*1024**3:
            raise OSError("Less than 4 GiB free for remaining geometry and clipping")
        t0=time.monotonic()
        stage=local/("stage-"+uuid.uuid4().hex)
        stage.mkdir()
        model(doc,start,i,stage)
        base=stage/dest.name
        cmd=[str(BAKER),str(stage/"model.gltf"),"-o",str(base),"--grid-layout",
             *map(str,[*spec["origin"],spec["pitch"],*[spec["side"]]*3]),
             "-l","3","-s","1024","-t",str(args.threads),"--clip-backend","cpu",
             "--projection-backend","slang","--tmp-dir",str(stage/"scratch"),"--clean"]
        print(f"Start {name} {spec['name']} {spec['side']}^3, {spec['triangles']} triangles",flush=True)
        with (local/"bake.log").open("wb") as log:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if result.returncode:
            raise RuntimeError(f"{name} failed ({result.returncode}), see {local/'bake.log'}")
        measures=inspect(base,spec)
        for s in FILES:
            os.replace(str(base)+s,str(dest)+s)
        record=dict(spec=spec,settings=settings,file=dest.relative_to(OUT).as_posix(),
                    seconds=time.monotonic()-t0,**measures)
        write_json(receipt,record)
        # Only reclaim the generated input files from this attempt.
        for path in stage.iterdir():
            if path.name in ("model.gltf","model.bin") or path.name.startswith("tex_"):
                path.unlink()
        scratch = stage/"scratch"
        if scratch.is_dir() and not any(scratch.iterdir()):
            scratch.rmdir()
        if not any(stage.iterdir()):
            stage.rmdir()
        print(f"Done {name} {record['levels']} {record['bytes']/2**20:.2f} MiB {record['seconds']:.1f}s",flush=True)
        return record

    indices=args.only or sorted(range(90),key=lambda i:-plans[i]["triangles"])
    if len(set(indices))!=len(indices) or not set(indices)<=set(range(90)):
        raise ValueError("Expected distinct building mesh indices in 0..89")
    # Each tower block uses about 19 GiB just for the expanded texture
    # pyramids. Avoid loading them together on a fresh run.
    towers = [i for i in indices if i in (66,68)]
    records = [bake(i) for i in towers]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records.extend(pool.map(bake,[i for i in indices if i not in towers]))
    if args.only:
        return
    records.sort(key=lambda r:r["spec"]["mesh"])
    assert digest(SOURCE)==source_hash
    export_scene_parts(SOURCE, OUT)
    write_json(OUT/"instances.json",dict(prototypes=[dict(file=r["file"]) for r in records],instances=instances))
    write_json(OUT/"bake-summary.json",dict(source=str(SOURCE),settings=settings,instances=len(instances),
               excluded_meshes=EXCLUDE,prototype_count=len(records),grid_bytes=sum(r["bytes"] for r in records),
               meshes=[{k:v for k,v in r.items() if k!="settings"} for r in records]))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--threads",type=int,default=12)
    cli.add_argument("--only",nargs="+",type=int)
    run(cli.parse_args())
