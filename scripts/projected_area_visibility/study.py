"""Paired, diffuse-only directional-light ablation, using the previous 1024 spp Mesh PT references."""
import hashlib, json, math, os, shutil, struct, subprocess, sys, time
from pathlib import Path
import numpy as np

scripts = Path(__file__).resolve().parent
root = scripts.parents[1]
work = root/"build/voxel-area-comparison"
archive = root/"captures/Falcor-directional-diffuse"
out = root/"captures/Falcor-area-visibility"
store = root/"resource/comparison_bakes/ProjectedAreaVisibility"
runtime = work/"runtime"
models = {"Greasewood": "Scene/Greasewood/greasewood.glb",
          "JapaneseCypress": "Scene/Japanese Cypress/japanese tree.glb",
          "RainbowCoralReef": "build/reef-di-gi/assets/RainbowCoralReef.glb",
          "Arcade": "Scene/Arcade/Arcade.fbx"}
order = ["reef-64","greasewood-64","cypress-64","reef-256","greasewood-256","cypress-256","arcade-256","arcade-di"]
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def write(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def path_for(case):
    data=read(out/case/"project/control.json")["metrics"]
    name=data["scene"]
    return store/name/str(data["resolution"])/(name+".bin")
def inputs():
    work.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    manifest=read(archive/"manifest.json")
    for entry in read(archive/"metrics.json"):
        dest=out/entry["case"]
        dest.mkdir(parents=True,exist_ok=True)
        src=archive/entry["case"]
        shutil.copyfile(src/"measurements.json",dest/"control.json")
        shutil.copyfile(src/"ref.exr",dest/"ref.exr")
        for kind in ("off","on"):
            shutil.copyfile(src/(kind+".exr"),work/(entry["case"].replace("/","-")+"-"+kind+".exr"))
    write(out/"reference-manifest.json",manifest)
    # The reference treats foliage as opaque. Preserve geometry and embedded texture bytes.
    original=root/models["Greasewood"]
    copy=work/"greasewood-opaque.glb"
    with original.open("rb") as f,copy.open("wb") as g:
        magic,ver,length,n,kind=struct.unpack("<5I",f.read(20))
        doc=json.loads(f.read(n))
        for mat in doc["materials"]:
            if mat.get("alphaMode")=="BLEND":mat["alphaMode"]="OPAQUE"
        block=json.dumps(doc,separators=(",",":")).encode()
        block+=b" "*(-len(block)%4)
        g.write(struct.pack("<5I",magic,ver,length+len(block)-n,len(block),kind))
        g.write(block)
        shutil.copyfileobj(f,g)

def bake(case):
    grid=path_for(case)
    scene=grid.stem
    size=int(grid.parent.name)
    grid.parent.mkdir(parents=True,exist_ok=True)
    receipt=grid.parent/"bake.json"
    target=work/case
    temp=target/"embedded"
    temp.mkdir(parents=True,exist_ok=True)
    exe=root/"LargeSceneVoxelization/build/Release/LargeSceneVoxelization.exe"
    model=work/"greasewood-opaque.glb" if scene=="Greasewood" else root/models[scene]
    cmd=[str(exe),str(model),"-o",str(grid),"-r",str(size),"-l","0","-s","1024","-t","16",
         "--clip-backend","cpu","--projection-backend","slang","--projected-area-visibility",
         "--tmp-dir",str(target/"scratch"),"--clean"]
    if receipt.exists():
        prev=read(receipt)
        assert prev["command"]==cmd and prev["model_sha256"]==sha(model)
        for k,v in prev["sha256"].items():assert sha(Path(str(grid)+k))==v
        if prev["exe_sha256"]!=sha(exe):print("Reusing verified outputs of the recorded baker:",receipt)
        return
    print("Baking",case,flush=True)
    with (target/"bake.log").open("wb") as log:
        t=time.perf_counter()
        subprocess.run(cmd,cwd=root,env=dict(os.environ,TEMP=str(temp),TMP=str(temp)),check=True,
                       stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        elapsed=time.perf_counter()-t
    vpa=Path(str(grid)+".vpa")
    with vpa.open("rb") as f:
        magic,version,stride,count,size_bytes,_=struct.unpack("<4I2Q",f.read(32))
    assert magic==0x31415056 and version==1 and stride==64 and count>0 and size_bytes==grid.stat().st_size
    assert vpa.stat().st_size==32+64*count and Path(str(grid)+".vbm").stat().st_size==48+68*count
    area=np.memmap(vpa,dtype="<f4",mode="r",offset=32,shape=(count,16))
    assert np.isfinite(area).all() and area.min()>=0 and area.max()>0
    hashes={e:sha(Path(str(grid)+e)) for e in ("",".vmat",".vbm",".vpa",".meta")}
    prev=read(out/"reference-manifest.json")["grids"][case]["sha256"]
    same={k:prev[k]==hashes[k] for k in prev}
    write(receipt,dict(command=cmd,seconds=elapsed,scene=scene,size=size,model_sha256=sha(model),exe_sha256=sha(exe),
                       sha256=hashes,identical_to_previous_bake=same,records=count,vpa_bytes=vpa.stat().st_size,
                       max_total_area=float(area.max()),zero_nodes=int(np.sum(area.max(axis=1)==0))))
    print("Baked",case,count,round(elapsed,2),same,flush=True)

def prepare(plugin, runtime=runtime, out=out):
    """The experiment only disables GGX in an isolated copy of the render shaders."""
    release=root/"build/windows-ninja-msvc/bin/Release"
    if not runtime.exists():
        runtime.mkdir(parents=True)
        for item in release.iterdir():
            if item.is_dir() and item.name in {"D3D12","data","plugins","python","pythondist","scripts","shaders","usd"}:
                shutil.copytree(item,runtime/item.name,ignore=shutil.ignore_patterns("*.pdb","__pycache__","*.log","*.pyc"))
            if item.is_file() and (item.suffix.lower() in {".dll",".manifest"} or item.name in {"Mogwai.exe","settings.json"}):
                shutil.copy2(item,runtime/item.name)
    shutil.copy2(plugin,runtime/"plugins/Voxelization.dll")
    v=runtime/"shaders/RenderPasses/Voxelization"
    src=root/"Source/RenderPasses/Voxelization"
    for p in src.rglob("*.slang"):
        shutil.copy2(p,v/p.relative_to(src))
    def patch(path,pairs):
        s=path.read_text(encoding="utf8")
        for before,after in pairs:
            assert s.count(before)==1,before
            s=s.replace(before,after)
        path.write_text(s,encoding="utf8")
    patch(v/"Shading.slang",[("return diffuse * (l.z / Pi);","return diffuse / Pi * l.z;")])
    patch(v/"VisibleShading.slang",[
        ("return saturate(specularWeight);","return 0.f;"),
        ("return frostBite.eval(l, v, h) + cookTorrence.eval(l, v, h);","return frostBite.eval(l, v, h);"),
        ("bool sampleGGX = Next(sg) <= specularWeight;", "bool sampleGGX = false;"),
        ("return (1 - specularWeight) * frostBite.evalPdf(l, v, h) + specularWeight * cookTorrence.evalPdf(l, v, h);",
         "return frostBite.evalPdf(l, v, h);")])
    paths=[runtime/"plugins/Voxelization.dll",runtime/"Falcor.dll",v/"Shading.slang",v/"VisibleShading.slang",
           v/"RayMarching.ps.slang",v/"RayMarchingMaterial.slang",v/"VisibilityMask.slang"]
    write(out/"renderer.json",{p.relative_to(runtime).as_posix():sha(p) for p in paths})

def render(case):
    job=work/case
    job.mkdir(parents=True,exist_ok=True)
    ref=read(out/case/"project/control.json")
    m=ref["metrics"]
    settings=ref["passes"]["off"]
    grid=path_for(case)
    for suffix,digest in read(grid.parent/"bake.json")["sha256"].items():
        assert sha(Path(str(grid)+suffix))==digest
    angles=["project"] if m["scene"]=="Arcade" else ["project","side","back"]
    params=dict(settings["pass_properties"],voxelFile=str(grid),lambertDiffuse=True)
    cam=settings["camera"]
    text="camera=Camera()\n"
    for key in ("position","target","up"):
        text+=f"camera.{key}=float3(*{cam[key]})\n"
    text+=f"camera.focalLength={cam['focalLength']}\nsceneBuilder.addCamera(camera)\n"
    text+="sun=DirectionalLight('White directional')\n"
    text+=f"sun.intensity=float3(*{settings['intensity']})\nsun.direction=float3(*{settings['direction']})\nsceneBuilder.addLight(sun)\n"
    (job/"light.pyscene").write_text(text,encoding="utf8")
    n=m["resolution"]
    control=read(out/"reference-manifest.json")["grids"][case]
    cfg=dict(camera=cam,n=n,warmup=control["warmup"],spp=control["spp"],params=params,
             angles={k:read(out/case/k/"control.json")["passes"]["ref"]["direction"] for k in angles},
             plugin=sha(runtime/"plugins/Voxelization.dll"),bake=sha(grid.parent/"bake.json"))
    # Reconstruct directions before float32 normalization by DirectionalLight.
    # Re-normalizing a stored direction can shift a grazing shadow ray by one ULP.
    if "side" in angles:
        axis=np.array(cam["position"])-np.array(cam["target"])
        axis[1]=0
        f=axis/np.linalg.norm(axis)
        right=np.cross([0,1,0],f)
        for key,az,el in [("side",85,18),("back",155,24)]:
            a,b=map(math.radians,[az,el])
            direction=-(f*math.cos(a)+right*math.sin(a))*math.cos(b)-np.array([0,math.sin(b),0])
            np.testing.assert_allclose(direction,cfg["angles"][key],atol=1e-6)
            cfg["angles"][key]=direction.tolist()
    if (job/"verified.json").exists() and read(job/"verified.json")["cfg"]==cfg:return
    write(job/"cfg.json",cfg)
    status=job/"status.txt"
    status.write_text("running")
    args=[str(runtime/"Mogwai.exe"),"--headless","--width",str(n),"--height",str(n),
          "--script",str(scripts/"capture.py"),"--logfile",str(job/"mogwai.log")]
    print("Rendering",case,flush=True)
    with (job/"render.log").open("wb") as log:
        p=subprocess.run(args,cwd=root,env=dict(os.environ,FALCOR_DEVMODE="0",AREA_STUDY=str(job)),
                         stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    if p.returncode or status.read_text()!="ok":raise RuntimeError(p.returncode,status.read_text()[-900:])
    results={}
    for key in angles:
        rgb={k:np.load(job/f"{key}-{k}.npy") for k in ("off","mask","ratio")}
        assert all(a.shape==(n,n,3) and np.isfinite(a).all() and a.min()>=-1e-6 and a.max()>0 for a in rgb.values())
        assert np.max(rgb["ratio"]-rgb["off"])<=1e-6
        assert all(np.any(rgb["off"]!=rgb[k]) for k in ("ratio","mask"))
        results[key]={k:float(v.mean()) for k,v in rgb.items()}
    print(case,results,flush=True)
    write(job/"verified.json",dict(cfg=cfg,images=results))

if __name__=="__main__":
    if sys.argv[1]=="bake":
        if not (out/"reference-manifest.json").exists():inputs()
        for case in sys.argv[2:] or order:bake(case)
    elif sys.argv[1]=="prepare":
        plugin=work/"plugin/Voxelization.dll"
        if not plugin.exists():plugin=root/"build/windows-ninja-msvc/bin/Release/plugins/Voxelization.dll"
        prepare(Path(sys.argv[2]) if len(sys.argv)>2 else plugin)
    elif sys.argv[1]=="render":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8003)
        for case in sys.argv[2:] or order+["arcade-gi"]:render(case)
