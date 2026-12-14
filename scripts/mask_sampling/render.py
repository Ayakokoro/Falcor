"""Replay identical cameras and light sequences, with an independent off control per mask size."""
import ctypes, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from experiment import repo, work, read, write, grid, sha, jobs, original_grid, variant, layout
sys.path.insert(0,str(repo/"scripts/projected_area_visibility"))
import study

def renderer(n):
    # Paired and standard 8x8 masks have identical layouts and use the same renderer.
    return work/("8x8" if n=="8x8-paired" else str(n))

def render(case,n):
    orig=study.work/case
    job=work/str(n)/case
    job.mkdir(parents=True,exist_ok=True)
    runtime=renderer(n)/"runtime"
    path=original_grid(case) if n==32 else grid(case,n)
    receipt=read(path.parent/"bake.json")
    for suffix,digest in receipt["sha256" if n==32 else "hashes"].items():
        assert sha(Path(str(path)+suffix))==digest
    cfg=read(orig/"verified.json")["cfg"]
    cfg.update(modes=[["off",2],["mask",1]],samples=layout(n)[0],plugin=sha(runtime/"plugins/Voxelization.dll"),
               renderer=sha(renderer(n)/"renderer.json"),bake=sha(path.parent/"bake.json"))
    if isinstance(n,str):cfg.update(maskResolution=layout(n)[1],variant=n)
    cfg["params"]["voxelFile"]=str(path)
    assert cfg["spp"]==1024 and cfg["params"]["lambertDiffuse"]
    if (job/"verified.json").exists() and read(job/"verified.json")["cfg"]==cfg:return
    print("Rendering",case,n,flush=True)
    shutil.copy2(orig/"light.pyscene",job/"light.pyscene")
    write(job/"cfg.json",cfg)
    status=job/"status.txt"
    status.write_text("running")
    args=[str(runtime/"Mogwai.exe"),"--headless","--width",str(cfg["n"]),"--height",str(cfg["n"]),
          "--script",str(study.scripts/"capture.py"),"--logfile",str(job/"mogwai.log")]
    with (job/"render.log").open("wb") as log:
        start=time.perf_counter()
        p=subprocess.run(args,cwd=repo,env=dict(os.environ,FALCOR_DEVMODE="0",AREA_STUDY=str(job)),
                         stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        elapsed=time.perf_counter()-start
    if p.returncode or status.read_text()!="ok":raise RuntimeError(p.returncode,status.read_text()[-900:])
    results={}
    for key in cfg["angles"]:
        off,mask=(np.load(job/f"{key}-{k}.npy") for k in ("off","mask"))
        assert all(a.shape==(cfg["n"],cfg["n"],3) and np.isfinite(a).all() and a.min()>=-1e-6 and a.max()>0 for a in (off,mask))
        assert np.any(off!=mask) and np.max(mask-off)<=1e-6
        oldOff,oldMask=(np.load(orig/f"{key}-{k}.npy") for k in ("off","mask"))
        results[key]=dict(off_max_delta=float(np.abs(off-oldOff).max()),mask_max_delta=float(np.abs(mask-oldMask).max()))
    print(case,n,round(elapsed,2),results,flush=True)
    write(job/"verified.json",dict(cfg=cfg,results=results,wall_seconds=elapsed))

if __name__=="__main__":
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    for n in map(variant,sys.argv[1:]):
        target=renderer(n)
        study.prepare(target/"plugin/Voxelization.dll",target/"runtime",target)
        for case in jobs+["arcade-gi"]:render(case,n)
