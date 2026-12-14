"""Angular-resolution ablation and equal-byte comparison against the surface study."""
from pathlib import Path
import json, sys
import numpy as np
from PIL import Image
from experiment import jobs, grid, masks, layout, here, out as surface, previous, work, read, write, sha
from results import lights, read_image, png, save, table, sheet, save_images

out=surface.parent/"Falcor-mask-directions"
variants={"coarse":"4x4","fine":"8x8","paired":"8x8-paired","dense":128}
labels={"ref":"Mesh PT","off":"关闭掩码","coarse":"4×4 · 32 样本","fine":"8×8 · 32 样本",
        "paired":"8×8 · 32 样本 · 原筛选","dense":"4×4 · 128 样本"}

def inspect(case):
    ref=grid(case,32)
    old=masks(ref,32)
    meta=old[:,-1]
    total=int(np.bitwise_count(meta&255).sum())
    data=dict(grid=case,records=len(meta),lobes=total)
    for name,key in variants.items():
        p=grid(case,key)
        b=read(p.parent/"bake.json")
        assert b["material_equal"] and b["geometry_equal"]
        assert sha(p)==sha(ref) and sha(Path(str(p)+".vmat"),80)==sha(Path(str(ref)+".vmat"),80)
        assert b["hashes"][".vbm"]==sha(Path(str(p)+".vbm"))
        raw=masks(p,key)
        np.testing.assert_array_equal(raw[:,-1]&255,meta&255)
        if name=="coarse":np.testing.assert_array_equal(raw,old)
        if name=="paired":np.testing.assert_array_equal(raw[:,-1],meta)
        data[name+"_stride"]=raw.shape[1]*4
        data[name+"_mask_bytes"]=Path(str(p)+".vbm").stat().st_size
        data[name+"_total_bytes"]=data[name+"_mask_bytes"]+p.stat().st_size+Path(str(p)+".vmat").stat().st_size
        data[name+"_invalid"]=total-int(np.bitwise_count(raw[:,-1]>>8).sum())
        if name in ("fine","coarse"):data[name+"_seconds"]=b["wall_seconds"]
        if name=="fine":
            valid=raw[:,-1]>>8
            data["recovered"]=int(np.bitwise_count(valid & ~(meta>>8)).sum())
            data["lost"]=int(np.bitwise_count((meta>>8) & ~valid).sum())
            # Check the upper 32 directions are not truncated or aliases of the lower half.
            assert raw[:,32:64].any() and not np.array_equal(raw[:,:32],raw[:,32:64])
    assert data["fine_stride"]==data["dense_stride"]==data["paired_stride"]==260
    assert data["coarse_stride"]==68 and data["coarse_invalid"]==data["fine_invalid"]+data["recovered"]-data["lost"]
    return data

def difference_maps(folder,r,images):
    def distance(a,b):
        return np.sqrt(np.mean((images[a].astype(float)-images[b])**2,axis=2))
    active=images["off"].max(axis=2)>0
    change=np.abs(np.asarray(png(images["fine"])).astype(int)-np.asarray(png(images["coarse"])).astype(int)).max(axis=2)
    r["lit_pixels"]=int(active.sum())
    r["changed_2codes_pct"]=100*float(np.mean(change[active]>=2))
    maps={"total":distance("coarse","fine"),"angular":distance("coarse","paired"),
          "selection":distance("paired","fine"),"gain":distance("coarse","ref")-distance("fine","ref")}
    r["map_limit"]=max(1e-12,float(np.percentile(maps["total"][active],99)))
    for name,values in maps.items():
        if name!="gain":r["delta_"+name+"_rmse"]=float(np.sqrt(np.mean(values**2)))
        c=np.where(values[:,:,None]>=0,[44,225,179] if name=="gain" else [255,229,168],[255,110,82])
        save(Image.fromarray(np.rint(c*np.clip(np.abs(values[:,:,None])/r["map_limit"],0,1)).astype("uint8")),folder/(name+".png"))

def measure(case,key):
    folder=out/case/key
    folder.mkdir(parents=True,exist_ok=True)
    control=read(previous/case/key/"control.json")
    m=control["metrics"]
    r=dict(id=case+"/"+key,scene=m["scene"],size=m["resolution"],mode=m["mode"],light=lights[key],spp=m["spp"])
    images={k:read_image(previous/case/key/(k+".exr")) for k in ("ref","off")}
    assert images["ref"].shape==(r["size"],r["size"],3)
    cfgs={}
    for name,variant in variants.items():
        job=work/str(variant)/case
        cfg=read(job/"verified.json")["cfg"]
        assert cfg["camera"]==control["passes"]["ref"]["camera"] and cfg["n"]==r["size"]
        assert cfg["spp"]==r["spp"]==1024
        assert cfg["params"]["maxBounce"]==control["passes"]["ref"]["pass_properties"]["maxSurfaceBounces"]
        assert (cfg["samples"],cfg.get("maskResolution",4))==layout(variant)
        assert cfg["params"]["voxelFile"]==str(grid(case,variant))
        assert cfg["bake"]==sha(grid(case,variant).parent/"bake.json")
        if cfgs:
            for k in ("angles","warmup","modes"):assert cfg[k]==cfgs["coarse"][k]
            assert dict(cfg["params"],voxelFile="")==dict(cfgs["coarse"]["params"],voxelFile="")
        cfgs[name]=cfg
        np.testing.assert_array_equal(images["off"],np.load(job/(key+"-off.npy")))
        images[name]=np.load(job/(key+"-mask.npy"))
    assert cfgs["paired"]["renderer"]==cfgs["fine"]["renderer"]
    np.testing.assert_array_equal(images["coarse"],read_image(previous/case/key/"mask.exr"))
    np.testing.assert_array_equal(images["dense"],read_image(surface/case/key/"mask128.exr"))
    save_images(folder,images,r)
    for k in variants:
        for base in ("off","coarse","dense"):
            r[k+"_vs_"+base+"_pct"]=100*(r[k+"_rmse"]/r[base+"_rmse"]-1)
    r["fine_vs_paired_pct"]=100*(r["fine_rmse"]/r["paired_rmse"]-1)
    difference_maps(folder,r,images)
    write(folder/"metrics.json",dict(metrics=r,reference=control["passes"]["ref"],configs=cfgs))
    for ev in (0,2,4):
        sheet(folder,r,ev,labels,"coarse","百分比为相对 4×4 方向、32 表面样本的全图线性 RGB RMSE 变化。原筛选沿用 4×4 的选点规则。右侧三档每条掩码记录均为 260 字节。")
    print(r["id"],round(r["fine_vs_coarse_pct"],3),round(r["paired_vs_coarse_pct"],3),flush=True)
    return r

def run():
    out.mkdir(parents=True,exist_ok=True)
    grids=[inspect(c) for c in jobs]
    table(out/"bakes.csv",grids)
    write(out/"grids.json",grids)
    if "--grids" in sys.argv:return
    rows=[measure(c,k) for c in jobs+["arcade-gi"] for k in (["project"] if c.startswith("arcade") else lights)]
    assert len(rows)==21
    table(out/"summary.csv",rows)
    write(out/"metrics.json",rows)
    template=(here/"directions.html").read_text(encoding="utf8")
    (out/"index.html").write_text(template.replace("__DATA__",json.dumps(rows,ensure_ascii=False))
        .replace("__GRIDS__",json.dumps(grids,ensure_ascii=False)),encoding="utf8")

if __name__=="__main__":run()
