"""Build a portable, local comparison of first hits, visibility and D3D12 timings."""
import argparse
import base64
import csv
import json
import re
import numpy as np

from Fields import HERE, OUT, COUNT, BASE, GAP, WIDTH, RATIOS, RENDER_METHODS
from Check import check_renewal_plus
from Render import display, png, srgb

SCENES = ("Iris","DragonGPIS","ChessSet","Statue","CoffeeMug")
METHODS = RENDER_METHODS
ALL = (*METHODS,"fine")


def read(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def write_csv(name, rows):
    if rows:
        with (OUT/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def sweep():
    ref = read("reference")["data"]
    raw = read("sweep")+read("cached")+read("delta")
    obs = {(r["kind"],r["a"],r["q"],r["method"]): r for r in raw}
    expected = len(BASE)*len(GAP)+len(WIDTH)*len(RATIOS)
    assert len(obs)==len(raw)==expected*len(ALL) and len(ref)==expected
    for row in raw:
        t = np.array(row["T"])
        assert (0<=t).all() and (t<=1).all() and (np.diff(t)<=0).all()
        assert np.allclose(t,np.array(row["transmitted"]).sum(axis=0)/row["samples"],atol=1.e-12)
    stack, scale = [], []
    for r in ref:
        a,q,kind = r["a"],r["q"],r["kind"]
        methods = {m:obs[kind,a,q,m] for m in ALL}
        if kind=="stack":
            for i in range(COUNT):
                row = dict(a=a, q=q, n=i+1, target=r["T"][i], grid_bound=r["grid_bound"][i],
                           local_model=r["macro"][i])
                row.update({m:y["T"][i] for m,y in methods.items()})
                stack.append(row)
        else:
            row = dict(length=a,ratio=q, d1=r["d1"]["T"], d3=r["d3"]["T"], local_model=r["macro"],
                       corrected1=r["d1"]["corrected_macro"], corrected3=r["d3"]["corrected_macro"],
                       grid_bound1=r["d1"]["grid_bound"], grid_bound3=r["d3"]["grid_bound"])
            row.update({m:y["T"][0] for m,y in methods.items()})
            scale.append(row)
    stats={}
    for method in ALL:
        err = np.array([abs(r[method]-r["target"]) for r in stack])
        stats[method] = dict(mae=float(err.mean()),maximum=float(err.max()),samples=obs["stack",0.,.125,method]["samples"])
    write_csv("layers",stack)
    write_csv("scale",scale)
    return dict(stack=stack,scale=scale,stackStats=stats,refSamples=ref[0]["samples"])


def panels(images, name):
    space=np.full((len(images[0]),8,3),.98)
    data=[]
    for image in images:
        if data:
            data.append(space)
        data.append(image)
    png(np.concatenate(data,axis=1),OUT/(name+".png"))


def pictures(partial=False):
    stencil={}
    tags=["lattice","macro","fast","macro-delta","lattice-full","macro-full","fast-full"]
    length=["length-"+k for k in ("lattice","two","macro","macro-delta")]
    if not partial or all((OUT/"stencil"/(k+".json")).exists() for k in length):
        tags.extend(length)
    for tag in tags:
        row=read("stencil/"+tag)
        if row.get("ms"):
            row["median"]=float(np.median(row["ms"]))
        with np.load(OUT/"stencil"/(tag+".npz")) as file:
            t=file["T"]
            for key in ("inside","outside"):
                assert abs(row[key]["T"]-t[file[key]].mean())<1e-9
        stencil[tag]=row
    panels([np.repeat(srgb(np.load(OUT/"stencil"/(m+".npz"))["T"])[...,None],3,axis=2)
            for m in ("lattice","macro")],"stencil-pair")
    if "length-lattice" in stencil:
        panels([np.repeat(srgb(np.load(OUT/"stencil"/(m+".npz"))["T"])[...,None],3,axis=2)
                for m in ("length-lattice","length-macro")],"length-pair")
    write_csv("stencil",[dict(variant=k,width=v["width"],height=v["height"],spp=v["samples"],
                  inside=v["inside"]["T"],outside=v["outside"]["T"],median_ms=v.get("median"))
                  for k,v in stencil.items()])
    iris=read("iris/oracle")
    target=np.load(OUT/"iris/reference.npz")["T"]
    radiances,trans=[],[]
    for name in ("lattice","macro"):
        entry=iris[name]={}
        for stage in ("primary","beauty"):
            with np.load(OUT/f"iris/{stage}-0.125-{name}.npz") as data:
                assert int(data["spp"])==1024 and data["octree"]
                rgba=data["rgba"].astype(float)
                if stage=="beauty":
                    radiances.append(display(rgba))
                    y=rgba[...,:3]@[.2126,.7152,.0722]
                    entry["luma"]=float(y.mean())
                else:
                    T=1.-rgba[...,3]
                    trans.append(T)
                    half=1.-data["half"][...,3]
                    abs_error=abs(T-target)
                    entry.update(T=float(T.mean()),mae=float(abs_error.mean()),
                                 rmse=float(np.sqrt(np.mean((T-target)**2))),
                                 split_mean_delta=float(2.*(T-half).mean()))
                    png(np.repeat(srgb(np.minimum(1.,2.*abs_error))[...,None],3,axis=2),
                        OUT/f"iris/error-{name}.png")
    iris["diff10"]=float((np.abs(trans[0]-trans[1])>.1).mean())
    panels(radiances,"iris-pair")
    panels([np.repeat(srgb(a)[...,None],3,axis=2) for a in (target,*trans)],"iris-transmission")
    return dict(stencil=stencil,iris=iris)


def shadows(partial):
    if partial and not all((OUT/f"{name}.json").exists() for name in ("shadow","shadow-reference")):
        return []
    raw = read("shadow")
    result=[]
    for r in read("shadow-reference"):
        if "renewal_plus" not in r:
            if partial:
                return []
            raise ValueError("Regenerate the Renewal+ reference with Shadow.py")
        row={k:r[k] for k in ("q","theta","samples","repeats","renewal_plus","renewal_plus_se","local","local_se")}
        for m in METHODS:
            entries=[x for x in raw if x["q"]==r["q"] and x["theta"]==r["theta"] and x["method"]==m]
            if len(entries)!=1:
                if partial:
                    return []
                raise ValueError(f"Expected one {m} result for q={r['q']}, angle={r['theta']}")
            x=entries[0]
            row[m]=x["mean"]
            row[m+"_se"]=x["se"]
            row[m+"_ms"]=float(np.median(x["ms"])) if x.get("ms") else None
            row["gpu_samples"]=x["samples"]
        result.append(row)
    write_csv("angles",result)
    return result


def timings(folder,partial):
    full={}
    compact=[]
    frames=[]
    for scene in SCENES:
        if partial and not (OUT/folder/(scene+".json")).exists():
            continue
        original=read(folder+"/"+scene)
        result={}
        for stage,methods in original["results"].items():
            if set(methods)!=set(METHODS):
                if partial:
                    continue
                raise ValueError("Missing a method")
            result[stage]={}
            for m in METHODS:
                row=methods[m]
                ms=np.array(row["ms"],dtype=float)
                if not partial:
                    assert ms.shape==(original["rounds"],original["frames"])
                for i,times in enumerate(ms):
                    for j,t in enumerate(times):
                        frames.append(dict(scene=scene,stage=stage,method=m,round=i+1,frame=j+1,ms=float(t)))
                record=dict(scene=scene,stage=stage,width=original["width"],height=original["height"],method=m,
                            median=float(np.median(ms)), speedup=methods["lattice"]["median"]/row["median"],
                            q25=float(np.quantile(ms,.25)),q75=float(np.quantile(ms,.75)),frames=ms.size,
                            forward=float(np.median(ms[0])),reverse=float(np.median(ms[1])) if len(ms)>1 else None,
                            mask_diff=row.get("mask_diff"), depth_mae=row.get("depth_mae"),
                            delta_y=row.get("delta_y"),delta_se=row.get("delta_se"), paired_samples=original["samples"])
                result[stage][m]=record
                compact.append(record)
        full[scene]=result
    write_csv("timings",compact)
    write_csv("frames",frames)
    return full


def assets(partial):
    assets, rows={},[]
    for scene in SCENES:
        if not (OUT/f"assets/{scene}/stats.json").exists():
            if not partial and scene!="Iris":
                raise ValueError("Missing asset results for "+scene)
            continue
        assets[scene]=read("assets/"+scene+"/stats")
        for k,group in assets[scene].items():
            for m,v in group.items():
                rows.append(dict(scene=scene,stage=k,method=m,**v))
    write_csv("assets",rows)
    return assets


def publish(args):
    data=sweep()
    data.update(pictures(args.partial))
    data.update(conditional=read("conditional"),width=read("width"),shadow=shadows(args.partial),
                bench=timings(args.bench,args.partial),assets=assets(args.partial))
    data["renewal_checks"]=check_renewal_plus()
    write_csv("renewal-checks",data["renewal_checks"])
    data["occlusion"]=[]
    data["patches"]=read("patches") if (OUT/"patches.json").exists() else []
    data["probes"]={}
    write_csv("patches",data["patches"])
    for scene in SCENES:
        if (OUT/"occlusion"/(scene+".json")).exists():
            data["occlusion"].extend(read("occlusion/"+scene))
        if (OUT/"probes"/(scene+".json")).exists():
            row=read("probes/"+scene)
            patch=next(r for r in data["patches"] if r["scene"]==scene and r["size"]==8)
            assert all(patch[k]==row[k] for k in ("x","y","validation","lattice","macro"))
            data["probes"][scene]=row
    write_csv("occlusion",[{k:v for k,v in row.items() if k!="ms"} for row in data["occlusion"]])
    write_csv("probes",[{k:v for k,v in row.items() if k!="example"} for row in data["probes"].values()])
    data["coffee"]=read("coffee-diagnostic") if (OUT/"coffee-diagnostic.json").exists() else []
    data["cacheError"]=read("cache-error")
    write_csv("cache-error",data["cacheError"])
    data["signed"]=read("signed-control/metrics") if not args.partial or (OUT/"signed-control/metrics.json").exists() else {}
    if data["signed"]:
        write_csv("signed",[dict(mode=k,**v) for k,v in data["signed"]["cases"].items()])
    data["legacy"]=None
    if (OUT/"before-guard/assets/CoffeeMug/stats.json").exists():
        data["legacy"]=read("before-guard/assets/CoffeeMug/stats")
        def transmission(path):
            with np.load(OUT/(path+".npz")) as x:
                return x["blocks"].mean(axis=0,dtype=float)
        lattice=transmission("assets/CoffeeMug/primary-lattice")
        old=transmission("before-guard/assets/CoffeeMug/primary-macro")
        new=transmission("assets/CoffeeMug/primary-macro")
        panels([np.repeat(srgb(x)[...,None],3,axis=2) for x in (lattice,old,new)],"coffee-comparison")
        data["legacy"]["outliers"]=[int(np.count_nonzero(abs(lattice-x)>.3)) for x in (old,new)]
    summary=json.dumps(data,separators=(",",":"),allow_nan=False)
    (OUT/"summary.json").write_text(summary,encoding="utf8")
    print("Stack",data["stackStats"],"\nIris",data["iris"],flush=True)
    if args.data_only:
        return
    template=(HERE/"Report.html.in").read_text(encoding="utf8")
    images=["stencil/"+m for m in data["stencil"]]
    images+=["iris/reference"]+["iris/"+key for m in ("lattice","macro")
                             for key in ("primary-0.125-"+m,"beauty-0.125-"+m,"error-"+m)]
    for scene, stages in data["assets"].items():
        images += [f"assets/{scene}/{stage}-{m}" for stage,rows in stages.items() for m in rows]
    for r in data["patches"]:
        if r["size"]==8:
            images += ["patches/"+r["scene"]+"-"+k for k in ("location","lattice","macro")]
    if data["legacy"]:
        images.append("before-guard/assets/CoffeeMug/primary-macro")
    blobs={}
    for key in images:
        raw=(OUT/(key+".png")).read_bytes()
        assert raw.startswith(b"\x89PNG")
        blobs[key]="data:image/png;base64,"+base64.b64encode(raw).decode("ascii")
    doc=template.replace("__RESULTS__",summary).replace("__IMAGES__",json.dumps(blobs,separators=(",",":")))
    assert not re.search(r"__(RESULTS|IMAGES)__",doc)
    dest=OUT/"report.html"
    dest.write_text(doc,encoding="utf8")
    print(dest,len(images),"figures",dest.stat().st_size,"bytes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--data-only",action="store_true")
    p.add_argument("--bench",default="release")
    publish(p.parse_args())
