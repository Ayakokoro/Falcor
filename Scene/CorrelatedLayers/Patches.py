"""Locate a high-difference tile using half the images. Measure on the other half."""
import json
import numpy as np
from Fields import OUT
from Render import png, srgb

MODELS = ("DragonGPIS","Statue","ChessSet","CoffeeMug")


def select(scene, size=8, draw=False):
    def blocks(k):
        with np.load(OUT/f"assets/{scene}/primary-{k}.npz") as f:
            assert f["spp"]==512
            return f["blocks"].astype(float)
    a,b = blocks("lattice"),blocks("macro")
    n,h,w = a.shape
    assert n==8 and h%size==w%size==0
    split = n//2
    diff=a-b
    scores=diff[:split].mean(0).reshape(h//size,size,w//size,size).mean(axis=(1,3))
    y,x=np.array(np.unravel_index(abs(scores).argmax(),scores.shape))*size
    y,x=int(y),int(x)
    def measure(img):
        v=img[split:,y:y+size,x:x+size].mean(axis=(1,2))
        return float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))
    check,se=measure(diff)
    row=dict(scene=scene,width=w,height=h,x=x,y=y,size=size,selection=float(scores[y//size,x//size]),
             validation=check,validation_se=se)
    for name,img in (("lattice",a),("macro",b),("macro-delta",blocks("macro-delta"))):
        row[name],row[name+"_se"]=measure(img)
    if draw:
        # Frame the region on the original transmission image, then show
        # identically exposed crops of the held-out samples.
        directory=OUT/"patches"
        directory.mkdir(exist_ok=True)
        def grey(v):
            return np.repeat(srgb(v)[...,None],3,axis=2)
        def mark(rgb,x,y):
            xs,xe=max(0,x-1),min(rgb.shape[1]-1,x+size)
            ys,ye=max(0,y-1),min(rgb.shape[0]-1,y+size)
            rgb[[ys,ye],xs:xe+1]=[1.,.31,.12]
            rgb[ys:ye+1,[xs,xe]]=[1.,.31,.12]
            return rgb
        png(mark(grey(a[split:].mean(0)),x,y),directory/(scene+"-location.png"))
        xx,yy=np.clip([x-16,y-16],0,[w-size-32,h-size-32])
        for k,image in (("lattice",a),("macro",b)):
            loc=image[split:,yy:yy+32+size,xx:xx+32+size].mean(0)
            crop=mark(grey(loc),x-xx,y-yy)
            png(np.repeat(np.repeat(crop,8,axis=0),8,axis=1),directory/(scene+"-"+k+".png"))
    return row


def main():
    records=[]
    for name in MODELS:
        for size in (8,16,32):
            r=select(name,size,draw=size==8)
            print(name,size,r["x"],r["y"],"selection / validation / SE",
                  *(round(r[k],6) for k in ("selection","validation","validation_se")))
            records.append(r)
    (OUT/"patches.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main()
