"""Generate material-free stationary priors on two synthetic trefoil mean fields."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build/kernel-study"
sys.path.insert(0,str(HERE.parent / "MountainCloud"))
from BakeSpatialCloud import write_cloud

ELL0, SIGMA, STEP = .04, .085, 1./32
ORIGIN = np.array([-1.75,-1.75,-1.125])
# First sweep: long-variance share at fixed long length.
# Second sweep: long length at fixed .90 share. Both keep the local slope moment fixed.
CASES = dict(one=(0.,.60), w50=(.5,.60), w90=(.9,.60), w975=(.975,.60),
             near90=(.9,.08), mid90=(.9,.20))


def trefoil():
    t = np.linspace(0,2*np.pi,3072,endpoint=False)
    curve = np.stack((.436*(np.sin(t)+2*np.sin(2*t)),
                      .436*(-np.cos(t)+2*np.cos(2*t))-.195,
                      -.43*np.sin(3*t)),axis=1)
    # Search the sampled center line, then project onto both adjacent segments.
    tree = cKDTree(curve)
    x,y,z = [np.arange(v,-v+.5*STEP,STEP) for v in ORIGIN]
    xy = np.stack(np.meshgrid(x,y),-1).reshape(-1,2)
    p = np.ones((len(xy),3))
    p[:,:2] = xy
    sdf = []
    for level in z:
        p[:,2] = level
        _,idx = tree.query(p,workers=4)
        d = p - curve[idx]
        def segment(delta):
            v = curve[(idx+delta)%len(t)] - curve[idx]
            s = np.clip((d*v).sum(-1)/(v*v).sum(-1),0.,1.)
            return np.linalg.norm(d-s[:,None]*v,axis=1)
        sdf.append(np.minimum(segment(1),segment(-1)).reshape(len(y),len(x)))
    return np.stack(sdf)-.205


def main():
    sdf = trefoil()
    # The same center line has a stochastic interior or a signed boundary.
    means = dict(medium=.95+np.maximum(sdf,0.)/.033, surface=sdf/.047)
    meta = {}
    for tag,(share,long) in CASES.items():
        short = np.sqrt((1.-share)/(ELL0**-2-share/long**2))
        assert np.isclose((1-share)/short**2+share/long**2, ELL0**-2)
        meta[tag] = dict(share=share, short=short, long=long, sigma=SIGMA)
        for kind,u in means.items():
            name = OUT/"fields"/(kind+"_"+tag)
            write_cloud(name,np.clip(u,-5.,5.),np.full_like(u,np.arcsin(np.sqrt(share))),
                        ORIGIN, STEP, short, long, SIGMA)
        print(tag,meta[tag],flush=True)
    (OUT/"fields"/"kernels.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
