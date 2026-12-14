"""Linear metrics, equal-exposure panels and an offline comparison page."""
import csv, hashlib, io, json
from pathlib import Path
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from study import work, out, read, write, path_for, scripts, order

names={"ref":"Mesh PT","off":"关闭","mask":"双向掩码","ratio":"投影面积比"}
lights={"project":"固定方向光","side":"低角度侧光","back":"侧逆光"}
W=np.array([.2126,.7152,.0722])
def read_image(p):
    with OpenEXR.File(str(p)) as f:return f.channels()["RGB"].pixels.copy()
def png(a):
    x=np.maximum(a.astype(float),0)
    y=np.clip(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0,1)
    return Image.fromarray(np.rint(255*np.where(y<=.0031308,12.92*y,1.055*y**(1/2.4)-.055)).astype("uint8"))
def save(im,p):
    info=PngImagePlugin.PngInfo()
    info.add(b"sRGB",bytes([0]))
    im.save(p,pnginfo=info)
def font(n,bold=False):
    return ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc",n)
def scale(im,n):
    return im.resize((n,n),Image.Resampling.NEAREST if n>=im.width else Image.Resampling.LANCZOS)
def rmse(a,b):
    return float(np.sqrt(np.mean((a.astype(float)-b)**2)))

def panel(r,ev):
    dest=out/r["id"]
    n=max(320,r["size"])
    sheet=Image.new("RGB",(4*n+76,n+174),"#f5f7fa")
    pen=ImageDraw.Draw(sheet)
    mode="GI · 3 次反弹" if r["mode"]=="GI" else "DI"
    title=f'{r["scene"]}    /    {r["size"]}³    /    {r["light"]}    /    {mode}    /    1024 spp    /    {ev if ev==0 else "+"+str(ev)} EV'
    pen.text((18,13),title,font=font(22,True),fill="#152c48")
    for i,(name,label) in enumerate(names.items()):
        x=17+i*(n+14)
        pen.text((x,58),label,font=font(19,True),fill="#12695e" if name==r["best"] else "#344864")
        with Image.open(dest/(name+(f"-ev{ev}" if ev else "")+".png")) as pic:
            sheet.paste(scale(pic,n),(x,94))
        e=r[name+"_rmse"]
        message=f'平均 Y   {r[name+"_y"]:.6f}' if i==0 else f'RMSE   {e:.6f}      亮度偏差   {r[name+"_bias_pct"]:+.1f}%'
        pen.text((x,109+n),message,font=font(15,True),fill="#12695e" if name==r["best"] else "#344864")
    pen.text((17,n+143),"数值基于全图线性 RGB。亮度偏差相对 Mesh PT 计算，绿色标记三种体素结果中 RMSE 最低的一项。",font=font(14),fill="#536480")
    save(sheet,dest/("comparison.png" if not ev else f"comparison-ev{ev}.png"))

def measure(case,key):
    job=work/case
    ctrl=read(out/case/key/"control.json")
    meta=ctrl["metrics"]
    cfg=read(job/"verified.json")["cfg"]
    dest=out/case/key
    ref=read_image(dest/"ref.exr")
    n=cfg["n"]
    assert n==meta["resolution"] and ref.shape==(n,n,3)
    assert cfg["spp"]==meta["spp"]==1024
    assert cfg["camera"]==ctrl["passes"]["ref"]["camera"]
    assert cfg["params"]["maxBounce"]==ctrl["passes"]["ref"]["pass_properties"]["maxSurfaceBounces"]
    buf=io.BytesIO()
    np.save(buf,ref)
    assert hashlib.sha256(buf.getvalue()).hexdigest()==ctrl["passes"]["ref"]["hash"]
    row=dict(id=case+"/"+key,scene=meta["scene"],mode=meta["mode"],size=n,light=lights[key],spp=cfg["spp"])
    for name in names:
        if name=="ref":image=ref
        else:
            image=np.load(job/(key+"-"+name+".npy"),allow_pickle=False)
            p=dest/(name+".exr")
            OpenEXR.File({"compression":OpenEXR.ZIP_COMPRESSION},{"RGB":np.ascontiguousarray(image)}).write(str(p))
            np.testing.assert_array_equal(read_image(p),image)
        if name in ("off","mask"):
            old=read_image(work/(case+"-"+key+"-"+("on" if name=="mask" else "off")+".exr"))
            row[name+"_replay_rmse"]=rmse(image,old)
        assert np.isfinite(image).all() and image.min()>=-1e-6
        y=float(np.mean(image@W))
        row[name+"_rmse"]=rmse(image,ref)
        row[name+"_y"]=y
        row[name+"_bias_pct"]=100*(y/row["ref_y"]-1)
        if name in ("mask","ratio"):
            row[name+"_vs_off_pct"]=100*(row[name+"_rmse"]/row["off_rmse"]-1)
        for ev in (0,2,4):
            pic=png(image*(2**ev))
            save(pic,dest/(name+(f"-ev{ev}" if ev else "")+".png"))
            if ev==0:row[name+"_png_rmse"]=rmse(np.asarray(pic),np.asarray(png(ref)))/255
    row["ratio_vs_mask_pct"]=100*(row["ratio_rmse"]/row["mask_rmse"]-1)
    row["best"]=min(("off","mask","ratio"),key=lambda k:row[k+"_rmse"])
    write(dest/"metrics.json",dict(measurements=row,direction=ctrl["passes"]["ref"]["direction"],
          camera=cfg["camera"],voxel_file=cfg["params"]["voxelFile"],intensity=ctrl["passes"]["ref"]["intensity"],
          modes=dict(mask=1,off=2,ratio=3),properties_shared={k:v for k,v in cfg["params"].items() if k!="internalVisibilityMode"}))
    for ev in (0,2,4):panel(row,ev)
    return row

def overview(rows,key):
    data=[r for r in rows if r["id"].endswith("/"+key)]
    sheet=Image.new("RGB",(1356,140+len(data)*263),"#f4f7fa")
    pen=ImageDraw.Draw(sheet)
    pen.text((19,14),f"体素内部可见性    /    {lights[key]}    /    Lambert    /    1024 spp    /    0 EV",font=font(25,True),fill="#132d47")
    pen.text((19,58),"左栏显示两种可见性近似相对关闭时的全图线性 RMSE 变化。负值表示更接近 Mesh PT。",font=font(16),fill="#455878")
    for i,name in enumerate(names.values()):pen.text((288+266*i,94),name,font=font(20,True),fill="#223954")
    for j,r in enumerate(data):
        y=132+263*j
        pen.text((20,y+36),r["scene"],font=font(22,True),fill="#1e3450")
        pen.text((20,y+75),f'{r["size"]}³    /    {r["mode"]}',font=font(18),fill="#405b7a")
        for i,k in enumerate(("mask","ratio")):
            d=r[k+"_vs_off_pct"]
            pen.text((20,y+119+34*i),f"{names[k]}    {d:+.2f}%",font=font(17,True),fill="#076b60" if d<0 else "#8e4522")
        for i,k in enumerate(names):
            with Image.open(out/r["id"]/(k+".png")) as pic:sheet.paste(scale(pic,250),(288+266*i,y))
    save(sheet,out/("overview.png" if key=="project" else key+".png"))

def table(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    rows=[]
    bakes=[]
    for case in order+["arcade-gi"]:
        grid=path_for(case)
        if case!="arcade-gi":
            b=read(grid.parent/"bake.json")
            bakes.append({k:b[k] for k in ("scene","size","records","seconds","vpa_bytes")}|dict(
                mask_bytes=Path(str(grid)+".vbm").stat().st_size,base_bytes=grid.stat().st_size+Path(str(grid)+".vmat").stat().st_size,
                file=str(grid)))
        for key in (lights if not case.startswith("arcade") else ("project",)):
            r=measure(case,key)
            rows.append(r)
            print(r["id"],r["best"],round(r["mask_vs_off_pct"],2),round(r["ratio_vs_off_pct"],2),r["off_replay_rmse"],r["mask_replay_rmse"])
    assert len(rows)==21
    write(out/"metrics.json",rows)
    table(out/"summary.csv",rows)
    table(out/"bakes.csv",bakes)
    for k in lights:overview(rows,k)
    template=(scripts/"viewer.html").read_text(encoding="utf8")
    (out/"index.html").write_text(template.replace("__DATA__",json.dumps(rows,ensure_ascii=False)),encoding="utf8")
