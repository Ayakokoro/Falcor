"""Nested mask sample ablation. Use the same clipping, octahedral directions and inputs as the area-ratio study."""
from pathlib import Path
import hashlib, json, os, shutil, struct, subprocess, sys, time
import numpy as np

here=Path(__file__).resolve().parent
repo=here.parents[1]
baker=repo/"LargeSceneVoxelization"
work=repo/"build/voxel-mask-sampling"
base=repo/"resource/comparison_bakes/ProjectedAreaVisibility"
dest=repo/"resource/comparison_bakes/MaskSampling"
previous=repo/"captures/Falcor-area-visibility"
out=repo/"captures/Falcor-mask-sampling"
jobs=["greasewood-64","cypress-64","reef-64","greasewood-256","cypress-256","reef-256","arcade-256","arcade-di"]
def variant(arg):
    if arg in ("8x8","8x8-paired","4x4"):return arg
    n=int(arg)
    if n not in (32,128,512):raise ValueError(arg)
    return n
def layout(key):
    return (32,8 if key.startswith("8x8") else 4) if isinstance(key,str) else (key,4)
def flags_for(key):
    n,res=layout(key)
    flags=[f"/DLSV_MASK_SAMPLES={n}",f"/DLSV_MASK_RESOLUTION={res}"]
    if key=="8x8-paired":flags.append("/DLSV_MASK_PAIRED=1")
    return flags
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf8")
def sha(p,skip=0):
    with p.open("rb") as f:
        f.seek(skip)
        return hashlib.file_digest(f,"sha256").hexdigest()
def grid(case,n):
    r=read(previous/case/"project/control.json")["metrics"]
    return dest/str(n)/r["scene"]/str(r["resolution"])/(r["scene"]+".bin")

def original_grid(case):
    return base/grid(case,32).relative_to(dest/"32")

def build(n):
    """Build with the existing Windows SDK and dependencies, without modifying the shared binaries."""
    d=work/str(n)/"baker"
    (d/"shaders").mkdir(parents=True,exist_ok=True)
    dep=baker/"build/_deps"
    slang=repo/"external/packman/slang"
    includes=[baker,dep/"glm-src",dep/"stb-src",repo/"external/fmt/include",dep/"assimp-src/include",dep/"assimp-build/include",slang/"include"]
    flags=["/nologo","/W3","/EHsc","/std:c++20","/MD","/GL","/arch:AVX2","/O2","/Ob2","/fp:fast","/DNDEBUG",
           "/DWIN32","/D_WINDOWS","/DFMT_SHARED","/DLSV_HAS_SLANG=1",*flags_for(n)]
    libs=[dep/"fmt-build/Release/fmt.lib",dep/"assimp-build/lib/Release/assimp-vc143-mt.lib",
          dep/"assimp-build/contrib/zlib/Release/zlibstatic.lib",slang/"lib/gfx.lib",slang/"lib/slang.lib"]
    print("Compiling isolated baker",n,flush=True)
    with (d/"compile.log").open("wb") as log:
        subprocess.run(["cl.exe",*flags,*["/I"+str(p) for p in includes],"/MP4","/c",
                        *[str(baker/(f+".cpp")) for f in ("main","SlangProjection","VoxelizationCore","PbrtSceneLoader")]],
                       cwd=d,check=True,stdout=log,stderr=subprocess.STDOUT)
        subprocess.run(["link.exe","/NOLOGO","/LTCG","/out:LargeSceneVoxelization.exe","main.obj","SlangProjection.obj",
                        "VoxelizationCore.obj","PbrtSceneLoader.obj",*map(str,libs),"user32.lib","advapi32.lib","shell32.lib",
                        "ole32.lib","oleaut32.lib","uuid.lib","gdi32.lib","comdlg32.lib","winspool.lib"],
                       cwd=d,check=True,stdout=log,stderr=subprocess.STDOUT)
    for p in (baker/"build/Release").glob("*.dll"):shutil.copy2(p,d/p.name)
    for p in baker.glob("*.slang"):shutil.copy2(p,d/"shaders"/p.name)

def masks(path,key):
    n,resolution=layout(key)
    vbm=Path(str(path)+".vbm")
    with vbm.open("rb") as stream:
        magic,ver,h,stride,res,samples,count,flags,size,fnv=struct.unpack("<8I2Q",stream.read(48))
    assert (magic,ver,h,stride,res,samples,flags)==(0x314d4256,1,48,resolution**2*n//8+4,resolution,n,0)
    assert vbm.stat().st_size==h+stride*count and path.stat().st_size==size
    return np.memmap(vbm,"<u4","r",offset=48,shape=(count,stride//4))

def bake(case,n):
    path=grid(case,n)
    source=original_grid(case)
    baseline=read(source.parent/"bake.json")
    d=work/str(n)/case
    tmp=d/"embedded"
    tmp.mkdir(exist_ok=True,parents=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    exe=d.parent/"baker/LargeSceneVoxelization.exe"
    args=baseline["command"].copy()
    args[0]=str(exe)
    args[args.index("-o")+1]=str(path)
    args[args.index("--tmp-dir")+1]=str(d/"scratch")
    args.remove("--projected-area-visibility")
    assert sha(Path(args[1]))==baseline["model_sha256"]
    receipt=path.parent/"bake.json"
    if receipt.exists():
        r=read(receipt)
        assert r["cmd"]==args
        for k,v in r["hashes"].items():assert sha(Path(str(path)+k))==v
        return
    print("Baking",case,n,flush=True)
    with (d/"bake.log").open("wb") as log:
        start=time.perf_counter()
        subprocess.run(args,cwd=repo,env=dict(os.environ,TMP=str(tmp),TEMP=str(tmp)),stdout=log,
                       stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        elapsed=time.perf_counter()-start
    a=masks(path,n)
    ref=masks(source,32)
    assert len(a)==len(ref) and np.array_equal(a[:,-1]&255,ref[:,-1]&255)
    bits=np.array([v.bit_count() for v in range(256)])
    invalid=int(np.sum(bits[a[:,-1]&255]-bits[a[:,-1]>>8]))
    hashes={s:sha(Path(str(path)+s)) for s in ("",".vbm",".vmat")}
    # Ignore the geometry/mask fingerprints in the header, then compare every lobe.
    same_material=sha(Path(str(path)+".vmat"),80)==sha(Path(str(source)+".vmat"),80)
    same_geo=hashes[""]==baseline["sha256"][""]
    if n in (32,"4x4"):
        assert all(v==baseline["sha256"][s] for s,v in hashes.items())
    write(receipt,dict(case=case,samples=layout(n)[0],resolution=layout(n)[1],variant=n,cmd=args,wall_seconds=elapsed,records=len(a),invalid_lobes=invalid,
                       material_equal=same_material,geometry_equal=same_geo,hashes=hashes,exe_sha256=sha(exe)))
    print("Baked",case,n,round(elapsed,2),"s, invalid",invalid,"matches",same_geo,same_material,flush=True)

if __name__=="__main__":
    for n in map(variant,sys.argv[2:]):
        if sys.argv[1]=="build":build(n)
        elif sys.argv[1]=="bake":
            for case in jobs:bake(case,n)
