"""Linear EXRs and a matched-exposure viewer for the nested mask experiment."""
import hashlib, io, json, shutil, sys
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw
from experiment import jobs, grid, original_grid, here, repo, out, previous, work, read, write
from verify import sizes
sys.path.insert(0,str(repo/"scripts/projected_area_visibility"))
from report import W, lights, read_image, png, save, scale, font, rmse, table

labels={"ref":"Mesh PT","off":"关闭掩码","mask32":"32 样本","mask128":"128 样本","mask512":"512 样本"}

def sheet(folder,r,ev,labels=labels,baseline="32",caption=None):
    n=max(288,r["size"])
    canvas=Image.new("RGB",(len(labels)*(n+15)+21,n+172),"#f4f7fa")
    d=ImageDraw.Draw(canvas)
    desc="GI · 3 次反弹" if r["mode"]=="GI" else "DI"
    title=f'{r["scene"]}    /    {r["size"]}³    /    {desc}    /    {r["light"]}    /    1024 spp    /    {ev:+} EV'
    d.text((19,14),title,font=font(22,True),fill="#152c48")
    for i,(name,label) in enumerate(labels.items()):
        x=18+(n+15)*i
        color="#006e60" if name==r["best"] else "#344864"
        d.text((x,58),label,font=font(18,True),fill=color)
        with Image.open(folder/(name+(f"-ev{ev}" if ev else "")+".png")) as image:
            canvas.paste(scale(image,n),(x,91))
        stat=f'平均 Y   {r[name+"_y"]:.7f}' if i==0 else f'RMSE   {r[name+"_rmse"]:.7f}'
        if i>2:stat+=f'    {r[name+"_vs_"+baseline+"_pct"]:+.3f}%'
        d.text((x,n+102),stat,font=font(15,True),fill=color)
    d.text((18,n+136),caption or "每体素共用 16 个方向。百分比为相对 32 样本的全图线性 RGB RMSE 变化，负值表示更接近 Mesh PT。",font=font(14),fill="#536480")
    save(canvas,folder/("comparison.png" if not ev else f"comparison-ev{ev}.png"))

def save_images(folder,images,row):
    ref=images["ref"]
    for name,image in images.items():
        assert image.shape==ref.shape and np.isfinite(image).all() and image.min()>=-1e-6
        p=folder/(name+".exr")
        if name=="ref":shutil.copy2(previous/row["id"]/"ref.exr",p)
        else:OpenEXR.File({"compression":OpenEXR.ZIP_COMPRESSION},{"RGB":np.ascontiguousarray(image)}).write(str(p))
        np.testing.assert_array_equal(read_image(p),image)
        row[name+"_rmse"]=rmse(image,ref)
        row[name+"_y"]=float(np.mean(image@W))
        row[name+"_bias_pct"]=100*(row[name+"_y"]/row["ref_y"]-1)
        for ev in (0,2,4):
            save(png(image*(2**ev)),folder/(name+(f"-ev{ev}" if ev else "")+".png"))
    row["best"]=min(list(images)[1:],key=lambda k:row[k+"_rmse"])

def measure(case,key):
    old=previous/case/key
    folder=out/case/key
    folder.mkdir(parents=True,exist_ok=True)
    control=read(old/"control.json")
    meta=control["metrics"]
    ref=read_image(old/"ref.exr")
    buf=io.BytesIO()
    np.save(buf,ref)
    assert hashlib.sha256(buf.getvalue()).hexdigest()==control["passes"]["ref"]["hash"]
    n=meta["resolution"]
    assert ref.shape==(n,n,3) and meta["spp"]==1024
    images=dict(ref=ref,off=read_image(old/"off.exr"))
    configs={}
    for s in sizes:
        job=work/str(s)/case
        cfg=read(job/"verified.json")["cfg"]
        assert cfg["camera"]==control["passes"]["ref"]["camera"]
        assert cfg["params"]["maxBounce"]==control["passes"]["ref"]["pass_properties"]["maxSurfaceBounces"]
        assert cfg["spp"]==1024 and cfg["n"]==n and cfg["samples"]==s
        assert cfg["params"]["voxelFile"]==str(original_grid(case) if s==32 else grid(case,s))
        if s>32:
            for k in ("angles","warmup","modes","camera"):assert cfg[k]==configs[32][k]
            assert dict(cfg["params"],voxelFile="")==dict(configs[32]["params"],voxelFile="")
        configs[s]=cfg
        np.testing.assert_array_equal(images["off"],np.load(job/(key+"-off.npy")))
        mask=np.load(job/(key+"-mask.npy"))
        if s==32:np.testing.assert_array_equal(mask,read_image(old/"mask.exr"))
        images["mask"+str(s)]=mask
    row=dict(id=case+"/"+key,scene=meta["scene"],mode=meta["mode"],size=n,light=lights[key],spp=1024)
    save_images(folder,images,row)
    for name in images:
        if name.startswith("mask"):
            for base,label in (("mask32","32"),("off","off")):
                row[name+"_vs_"+label+"_pct"]=100*(row[name+"_rmse"]/row[base+"_rmse"]-1)
    row["mask512_vs_128_pct"]=100*(row["mask512_rmse"]/row["mask128_rmse"]-1)
    for a,b in ((32,128),(128,512),(32,512)):
        row[f"delta_{a}_{b}_rmse"]=rmse(images[f"mask{a}"],images[f"mask{b}"])
    row["step_ratio"]=row["delta_128_512_rmse"]/row["delta_32_128_rmse"]
    # Visibility can only affect pixels receiving some radiance in the off control.
    active=images["off"].max(axis=2)>0
    row["lit_pixels"]=int(active.sum())
    rgb8=lambda name:np.asarray(png(images[name])).astype(int)
    changes=np.max(np.abs(rgb8("mask32")-rgb8("mask512")),axis=2)[active]
    row["changed_2codes_pct"]=float(np.mean(changes>=2)*100)
    row["changed_5codes_pct"]=float(np.mean(changes>=5)*100)
    # Identical linear scale for the two difference maps and the signed change in error.
    error=lambda a,b:np.sqrt(np.mean((images[a].astype(float)-images[b])**2,axis=2))
    maps=[error("mask32","mask128"),error("mask128","mask512"),error("mask32","mask512"),
          error("mask32","ref")-error("mask512","ref")]
    limit=max(1e-12,float(np.percentile(maps[2][active],99)))
    row["map_limit"]=limit
    for name,value in zip(["step1","step2","total","gain"],maps):
        pos=np.array([44,225,179]) if name=="gain" else np.array([255,229,168])
        color=np.where(value[:,:,None]>=0,pos,np.array([255,110,82]))
        rgb=np.rint(np.clip(np.abs(value)/limit,0,1)[:,:,None]*color).astype("uint8")
        save(Image.fromarray(rgb),folder/(name+".png"))
    write(folder/"metrics.json",dict(metrics=row,settings=configs,reference=control["passes"]["ref"]))
    for ev in (0,2,4):sheet(folder,row,ev)
    print(row["id"],round(row["mask512_vs_32_pct"],4),flush=True)
    return row

def run():
    rows=[measure(case,key) for case in jobs+["arcade-gi"] for key in (lights if not case.startswith("arcade") else ["project"])]
    assert len(rows)==21
    table(out/"summary.csv",rows)
    write(out/"metrics.json",rows)
    grids=read(out/"grids.json")
    for g in grids:
        for n in sizes:
            g[f"seconds_{n}"]=read(grid(g["grid"],n).parent/"bake.json")["wall_seconds"]
            g[f"missing_pct_{n}"]=100*g[f"missing_{n}"]/g["front"]
    table(out/"bakes.csv",grids)
    template=(here/"viewer.html").read_text(encoding="utf8")
    (out/"index.html").write_text(template.replace("__DATA__",json.dumps(rows,ensure_ascii=False))
        .replace("__GRIDS__",json.dumps(grids,ensure_ascii=False)),encoding="utf8")

if __name__=="__main__":run()
