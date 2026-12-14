"""Bake aligned M1 regions with 3 additional LODs. Resume via tile checkpoints."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import time

repo = Path(__file__).resolve().parents[2]
root = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
assets = Path(os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
exe = repo / "LargeSceneVoxelization/build/Release/LargeSceneVoxelization.exe"
src = root / "grids/isMountainB"
blocks = {"A": (4,5,14), "B": (5,5,14)}
corner = {"C": (32, (12,11,29)), "D": (64, (24,22,57)), "E": (64, (24,23,57))}


def commit_free():
    mem = ctypes.create_string_buffer(64)
    ctypes.c_uint32.from_buffer(mem).value = len(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(mem):
        raise ctypes.WinError()
    return ctypes.c_uint64.from_buffer(mem,32).value / 2**30


def inspect_grid(path, index, divisions=16):
    width = 1024 // divisions
    return inspect_region(path, tuple(width * i for i in index), width, 8)


def inspect_region(path, low, width, scale):
    """Validate a cubic replacement with origin and extent given in parent cells."""
    with (src/"isMountainB.bin").open("rb") as f:
        parent = struct.unpack("<6f3I", f.read(36))
    assert parent[6:] == (1024,1024,1024)
    with path.open("rb") as f:
        header = f.read(100)
    origin = struct.unpack_from("<3f", header)
    pitch = struct.unpack_from("<3f", header, 12)
    assert pitch == (parent[3]/scale,)*3
    edge = width * scale
    depth = edge.bit_length()-1
    assert max(abs(origin[k]-parent[k]-low[k]*parent[3]) for k in range(3)) < 0.01
    assert struct.unpack_from("<3I",header,24) == (edge,)*3
    assert struct.unpack_from("<I",header,56)[0] == depth
    counts = struct.unpack_from(f"<{depth+1}I",header,60)
    n = sum(counts[-4:])
    assert n == struct.unpack_from("<Q",header,40)[0]
    assert path.stat().st_size == 60+4*len(counts)+12*sum(counts)+176*n
    material = Path(str(path)+".vmat")
    with material.open("rb") as f:
        mh = struct.unpack("<8I4Q4I", f.read(80))
    assert mh[:8] == (0x32544d56,2,80,12,n,8,depth,3) and mh[8]==path.stat().st_size and mh[10]==0
    pool = material.stat().st_size-80-n*12
    assert 0 < pool <= 8*44*n and pool%44==0
    return dict(origin=origin,pitch=pitch[0],levels=counts[:-5:-1],payloads=n,
                bytes=path.stat().st_size+material.stat().st_size,
                gpu_bytes=sum(counts)*12+n*188+76*(pool//44))


def bake(out, regions):
    out.mkdir(parents=True,exist_ok=True)
    status = {}
    jobs = {}
    for name, (divisions,index) in regions.items():
        folder=out/name
        folder.mkdir(exist_ok=True)
        target = folder / f"mountainB-{name}.bin"
        if Path(str(target)+".meta").is_file():
            status[name]=dict(state="complete",**inspect_grid(target,index,divisions))
            continue
        log=folder/f"bake-{time.time_ns()}.log"
        cmd=[str(exe),str(src/"source.pbrt"),"--pbrt-root",str(assets),"--pbrt-diffuse-fallback",
             "-r","8192","--grid-block",str(divisions),*map(str,index),"-s","1024","-l","3",
             "--clip-tile-size","16","--tile-workers","4","--threads","8",
             "--max-polygons-per-node","0","--no-visibility-bitmask","--clean",
             "--tile-checkpoints",str(folder/"checkpoints"),"--tmp-dir",str(folder/"scratch"),
             "-o",str(target)]
        with log.open("wb") as stream:
            proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        status[name]=dict(state="active",pid=proc.pid,log=str(log),command=cmd)
        jobs[name]=(proc,target,time.monotonic())
        print("Started",name,proc.pid,log,flush=True)
    while True:
        free=commit_free()
        if jobs and free<3:
            name=next(reversed(jobs))
            proc=jobs[name][0]
            if proc.poll() is None:
                proc.terminate()
                status[name]["error"]="commit guard"
        for name,(proc,target,start) in list(jobs.items()):
            status[name]["seconds"]=round(time.monotonic()-start,1)
            if proc.poll() is None:
                continue
            del jobs[name]
            if proc.returncode:
                status[name].update(state="failed",code=proc.returncode)
            else:
                divisions,index=regions[name]
                status[name].update(state="complete",**inspect_grid(target,index,divisions))
            print(name,status[name]["state"],status[name]["seconds"],flush=True)
        result=out/"status.json"
        tmp=result.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(commit_free_gib=round(free,2),blocks=status),indent=2))
        try:
            tmp.replace(result)
        except PermissionError:
            if not jobs:
                raise
        if not jobs:
            break
        time.sleep(3)
    if not all(v["state"]=="complete" for v in status.values()):
        raise RuntimeError("Check block logs and rerun to resume checkpoints.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--corner",action="store_true",help="Bake C/D/E at the upper right of M1")
    args=parser.parse_args()
    default="refined/M1-corner" if args.corner else "refined/M1-AB"
    regions=corner if args.corner else {name:(16,index) for name,index in blocks.items()}
    bake((args.out or root/default).resolve(), regions)
