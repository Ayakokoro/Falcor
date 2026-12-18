"""Generate the self-contained kernel study from unshaded GPU sample moments."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/"build/kernel-study"
sys.path.insert(0,str(HERE.parent/"TungstenGPIS"))
from DenoiseReport import png

WEIGHT = ["one","w50","w90","w975"]
LENGTH = ["one","near90","mid90","w90"]
ORDER = ["macro",*WEIGHT,"near90","mid90"]
LABELS = dict(macro="Macrofacet",one="单核",w50="长核 50%",w90="长核 90%",w975="长核 97.5%",
              near90="长核长度 0.08",mid90="长核长度 0.20")
COLORS = dict(macro="#687785",one="#192e4a",w50="#137970",w90="#b46a0e",w975="#c03b43",
              near90="#137970",mid90="#c03b43")


def palette(x, rgb):
    t = np.clip(x,0.,1.)*(len(rgb)-1)
    j = np.minimum(t.astype(int),len(rgb)-2)
    colors = np.array(rgb,np.float32)/255.
    return colors[j]+(t-j)[...,None]*(colors[j+1]-colors[j])


def maps(data, ref):
    # hit is the probability, not opacity after tone mapping. For a black
    # absorber against uniform white light, the corresponding image is 1-hit.
    p = data["hit"]
    views = dict(hit=np.repeat(p[...,None],3,axis=-1))
    if "normal" in data:
        valid = np.maximum(p,1.e-9)
        offset = data["z"]/valid
        # Color only the conditional mean distance. Premultiply by coverage
        # to suppress statistically weak pixels at the edge.
        depth = palette((offset+.48)/1.10,[(46,86,169),(55,156,197),(78,207,184),(250,200,111),(255,243,208)])
        views["range"] = (.035 + (depth-.035)*p[...,None])
        # Fixed white directional normal display. Only a linear remapping
        # of the returned primary normals, no visibility or BSDF evaluation.
        light = np.array([-.64,.67,.38])
        grey = .55*p+.45*(data["normal"]@(light/np.linalg.norm(light)))
        views["normal"] = np.repeat(grey[...,None],3,axis=-1)
    views["difference"] = palette(.5+(p-ref),[(28,73,143),(66,149,184),(242,244,241),(236,148,62),(169,53,38)])
    return views


def gallery(folder,kind,models):
    root = folder/"images"
    root.mkdir(exist_ok=True)
    ref = np.load(folder/(kind+"_integral.npy"))
    mask = ref>.5
    if not mask.any():
        raise ValueError("Expected a nonempty common reference region")
    rows, pictures, strips = [], {}, {}
    for tag in ORDER:
        file = folder/(kind+"_"+tag+".npz")
        with np.load(file) as q:
            p = q["hit"]
            assert p.shape==ref.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
            count = q["frame_counts"].astype(float)/p.size
            if not np.isclose(count.mean(),p.mean(),atol=1.e-6):
                raise ValueError(f"Image and frame counts disagree in {file}")
            params = models.get(tag,{})
            stats = dict(kind=kind,tag=tag,width=len(p),spp=int(q["spp"]),pixels=int(mask.sum()),
                         share=params.get("share"),short=params.get("short"),long=params.get("long") if tag!="one" else None,
                         hit=float(p[mask].mean()),frame=float(count.mean()),
                         frame_ci=1.96*float(count.std(ddof=1)/np.sqrt(len(count))),
                         transmission=1.-float(p[mask].mean()),local=float(ref[mask].mean()),
                         depth=None if tag=="macro" else 7.5-float(q["z"].sum()/p.sum()))
            rows.append(stats)
            targets = maps(q,ref)
            light = folder/(kind+"_"+tag+"_lit.npz")
            if light.is_file():
                with np.load(light) as lit:
                    # One fixed display transform and exposure across all variants.
                    linear = np.clip(lit["radiance"],0.,1.)
                    srgb = np.where(linear<.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
                    targets["light"] = np.repeat(srgb[...,None],3,axis=-1)
                    stats.update(lit_spp=int(lit["spp"]),lit_width=int(lit["width"]),
                                 radiance=float(lit["radiance"].mean()))
            pictures[tag] = {view:png(rgb,root/f"{kind}_{tag}_{view}.png") for view,rgb in targets.items()}
            if tag!="macro":
                strips[tag] = targets
    for series,names in [("weights",WEIGHT),("lengths",LENGTH)]:
        for view in ("hit","range","normal","difference","light"):
            if not all(view in strips[t] for t in names):
                continue
            png(np.concatenate([strips[t][view] for t in names],axis=1),root/f"{kind}_{series}_{view}.png")
    return rows,pictures


def validation(folder):
    rows=[]
    for case in ("coarse","uncut","refined"):
        for kind in ("medium","surface"):
            row=dict(case=case, kind=kind)
            for tag in ("one","w90","w975"):
                path = folder/case/(kind+"_"+tag+".npz")
                if not path.exists():
                    return []
                with np.load(path) as a:
                    row.update(band=float(a["band"]),spacing=float(a["spacing"]),width=int(a["width"]),spp=int(a["spp"]))
                    row[tag] = float(a["hit"].mean())
            rows.append(row)
    return rows


def main():
    models = json.loads((BASE/"fields/kernels.json").read_text(encoding="utf8"))
    rows, images = [], {}
    for kind in ("medium","surface"):
        metrics,images[kind] = gallery(BASE,kind,models)
        rows.extend(metrics)
    data = dict(rows=rows,models=models,colors=COLORS,labels=LABELS,weight=WEIGHT,length=LENGTH,
                checks=validation(BASE))
    with (BASE/"metrics.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (BASE/"metrics.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    data["images"] = images
    html=(HERE/"Study.html").read_text(encoding="utf8").replace("__KERNEL_DATA__",json.dumps(data,ensure_ascii=False,allow_nan=False))
    (BASE/"report.html").write_text(html,encoding="utf8")
    print(BASE/"report.html")


if __name__=="__main__":
    main()
