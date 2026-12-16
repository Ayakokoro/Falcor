"""CPU covariance checks, optional GPU compatibility and end-to-end measurement checks."""
import argparse
import json
import math

import numpy as np
from Fields import OUT, HERE, SEED, RENDER_METHODS, field, falcor, renderer

def read(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf8"))


def check_renewal_plus():
    """Compare a conditioned 1D segment with the ideal SE in units ell=sigma=1."""
    t = np.linspace(0.,9.,91)
    t2 = t*t
    k = np.exp(-.5*t2)
    # Two entries of each observation are -mu(0) and (grad F-grad mu).d.
    targets = np.array([[0., 0.], [-.7, .9], [.3, -.35]])
    mean = (k[:,None]*np.column_stack((np.ones_like(t),t))) @ targets.T
    ideal = np.exp(-.5*(t[:,None]-t)**2) - np.outer(k,k)*(1.+np.outer(t,t))
    stats = []
    for step in (.5,.25):
        for phase in (0.,.13456,.5):
            # Include the full 3 ell support of each observation.
            x = t[:,None] - (np.arange(-4/step,13/step+1)+phase)*step
            v = np.clip(2.*(3.-np.abs(x)),0.,1.)
            g = .893243842*math.sqrt(step)*np.exp(-x*x)
            w = g*v*v*(3.-2*v)
            wt = -2.*x*w - 12.*g*np.sign(x)*v*(1.-v)
            B = np.stack([w[0],wt[0]])
            lift = np.linalg.solve(B@B.T,B).T
            residual = np.eye(w.shape[1])-lift@B
            # Every fresh draw matches both hit constraints exactly.
            np.testing.assert_allclose(B@lift,np.eye(2),atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(B@residual,0.,atol=1.e-12,rtol=0.)
            offset = w@lift@targets.T
            a = w@residual
            row = dict(step=step, phase=phase, mean_max=float(np.max(abs(offset-mean))),
                       covariance_max=float(np.max(abs(a@a.T-ideal))))
            assert max(row['mean_max'],row['covariance_max'])<.003, row
            stats.append(row)
    return stats


def gpu():
    f=falcor()
    app=f.Testbed(width=96,height=96,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE/"Axial.pyscene")
    app.scene.camera.aspectRatio=1.
    shape=(33,3,3)
    z=np.array([8.,.55]*16+[8.])[:,None,None]
    m=np.broadcast_to(z,shape)
    profiles=np.linspace(12.,16.,33)[:,None,None]
    steep=profiles.copy()
    steep[8:]+=1.5  # join between two compressed z-slabs
    sigma=np.linspace(.8,1.1,33)[:,None,None]
    grids={}
    for tag,sd,length in (("constant",1.,16.), ("linear",sigma,profiles), ("steep",sigma,steep),
                         ("full",sigma,np.broadcast_to(profiles,shape)), ("fullsigma",np.broadcast_to(sigma,shape),profiles)):
        grids[tag]=field(OUT/"fields"/("check-"+tag+".gpis"),m,sd,length,1.,(-1.,-1.,-32.))
    state=dict(sdfPrimaryAlbedo=True,sdfPrimaryDistance=True,sdfGroundEnabled=False)
    graph,gp=renderer(app,f,grids["constant"],"lattice",state)
    assert gp.properties["latticeKnotSubdivisions"]==0

    def draw(tag,n,step=.5,mode=0):
        gp.set_properties(dict(sdfFile=str(grids[tag]),seed=SEED,latticeKnotSubdivisions=n,
                               latticeSpacingInEll=step,latticeMode=mode))
        app.frame()
        rgb=graph.get_output("GPIS.color").to_numpy().copy().reshape(-1,4)
        if not np.isfinite(rgb).all() or not 0.02<(rgb[:,3]>0).mean()<.98:
            raise ValueError("Invalid coverage")
        return rgb

    for tag in grids:
        original=draw(tag,0)
        for n in (1,2):
            result=draw(tag,n)
            h=original[:,3]
            changed=float(((h>=0)!=(result[:,3]>=0)).mean())
            common=(h>=0)&(result[:,3]>=0)
            depth=float(np.median(abs(h[common]-result[common,3])))
            print("GPU",tag,n,"mask",changed,"median depth delta",depth,flush=True)
            assert changed < .006 and depth < .002
            assert np.array_equal(original,result) == (tag in ("full","steep"))
        assert np.array_equal(original,draw(tag,0))
    assert np.array_equal(draw("linear",0,step=.75),draw("linear",1,step=.75))
    assert np.array_equal(draw("constant",0,mode=2),draw("constant",1,mode=2))
    try:
        gp.set_properties({"latticeKnotSubdivisions":3})
    except Exception as e:
        if "latticeKnotSubdivisions" not in str(e):
            raise
    else:
        raise AssertionError("Invalid cache mode accepted")
    print("GPU fallback, default and property checks passed",flush=True)


def check_probe():
    from Probe import factor, visibility
    # Independent numerical target for a nonstationary pair with a
    # positive correlation. Also check the full factor of a smooth ramp.
    t=np.linspace(0.,1.,81)
    ell=.075+1.2*t*t
    for dim in (1,3):
        den=ell[:,None]**2+ell**2
        K=(2.*ell[:,None]*ell/den)**(.5*dim)*np.exp(-(t[:,None]-t)**2/den)
        W=factor(t,ell,(t-.4)**2,dim)
        np.testing.assert_allclose(W@W.T,K,atol=2.e-9,rtol=0.)
        i=np.array([8,16])
        expected=.25+np.arcsin(K[8,16])/(2.*np.pi)
        v,coarse,n=visibility(t[i],ell[i],np.zeros(2),np.array([True,False]),
                              65536,dim,np.random.default_rng(419))
        assert n==2 and abs(v-expected)<.003 and abs(coarse-.5)<1.e-12
    print("Probe factor and two-point probability checks passed")


def results():
    check_probe()
    d=read("summary")
    assert len(d["stack"])==512 and len(d["scale"])==15
    assert len(d["shadow"])==35
    pos,neg=(d["signed"]["cases"][key] for key in ("same","opposite"))
    assert pos["lattice"]-neg["lattice"]>.28 and pos["macro"]==neg["macro"]
    for method in ("lattice","fast","precise","fine","two"):
        assert d["stackStats"][method]["maximum"]<.006
    for method in ("macro","macro-delta"):
        assert max(abs(r[method]-r["local_model"]) for r in d["stack"]+d["scale"])<.006
    assert max(r["grid_bound"] for r in d["stack"])<.0002
    assert d["iris"]["lattice"]["mae"]<.012 and d["iris"]["macro"]["mae"]>.09
    for k in ("lattice","macro","fast"):
        for area in ("inside","outside"):
            s=d["stencil"]
            assert abs(s[k][area]["T"]-s[k+"-full"][area]["T"])<.002
    for area,q in (("inside",.125),("outside",2.)):
        ref=next(r for r in d["stack"] if r["n"]==8 and r["a"]==.5 and r["q"]==q)
        for method in ("lattice","macro","macro-delta"):
            expected=ref["target" if method=="lattice" else "local_model"]
            assert abs(s["length-"+method][area]["T"]-expected)<.002
    assert abs(s["length-macro"]["inside"]["T"]-s["length-macro"]["outside"]["T"])<.001
    cases={(r["q"],r["theta"]) for r in d["shadow"]}
    assert len(cases)==35
    assert len(d["renewal_checks"])==6
    for k in RENDER_METHODS:
        ref = "local" if k.startswith("macro") else "renewal_plus"
        err = max(abs(x[k]-x[ref]) for x in d["shadow"])
        print("Direct light",k,ref,"max error",err)
        assert err<.006
    # Strong influence of the current hit at short distances, vanishing at long distances.
    axial={r["q"]:r for r in d["shadow"] if r["theta"]==0.}
    assert axial[.125]["lattice"]-axial[.125]["macro"]>.23
    assert abs(axial[8.]["lattice"]-axial[8.]["macro"])<.004
    for r in d["conditional"]:
        assert abs(r["binary"]-r["conditional"])<6*r["paired_se"]
    assert len(d["cacheError"])==6
    for profile in ("constant","ramp","bend"):
        step,half=[r for r in d["cacheError"] if r["profile"]==profile]
        assert half["value_rms_max"]<step["value_rms_max"]<.01
        assert half["zero_mean_sign_max"]<step["zero_mean_sign_max"]<.003
    if d["legacy"]:
        assert d["assets"]["CoffeeMug"]["primary"]["macro"]["rms"] < d["legacy"]["primary"]["macro"]["rms"]
        assert d["legacy"]["outliers"][1] < d["legacy"]["outliers"][0]
    assert max(abs(r["Tbounded"]-r["T64"]) for r in d["coffee"])<.015
    assert len(d["bench"])==5 and len(d["patches"])==12 and len(d["probes"])==4
    for name,r in d["probes"].items():
        assert 0.<=r["d1"]<=1. and 0.<=r["local"]<=1.
        assert r["refinement"]>=-1.e-12 and r["refinement"]<.005
        assert abs(r["lattice"]-r["d1"])<.025 and abs(r["macro"]-r["local"])<.025
        if name in ("DragonGPIS","ChessSet"):
            assert r["d1"]-r["local"]>.05 and r["validation"]>.05
            assert r["example"] and len(r["example"]["minima"])>=2
            for key in ("survival","local"):
                assert np.diff(r["example"][key]).max()<1.e-8
        if name=="Statue":
            assert abs(r["entry_local"]-r["positive"])<abs(r["local"]-r["positive"])
    for r in d["occlusion"]:
        assert r["full"]>0 and r["any"]>0 and r["compared"]>0
        assert r["changed"]==0 and r["max_abs"]==0
    for name,stages in d["bench"].items():
        for stage,methods in stages.items():
            assert len(methods)==6
            assert all(m["median"]>0 for m in methods.values())
            if stage=="primary":
                assert methods["fast"]["mask_diff"]<.002
                if name=="CoffeeMug":
                    assert methods["fast"]["mask_diff"]==0 and methods["fast"]["depth_mae"]==0
    print("All reported numerical checks passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",action="store_true")
    p.add_argument("--results",action="store_true")
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    stats=check_renewal_plus()
    print("Renewal+ segment checks",stats,flush=True)
    (OUT/"renewal-checks.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    if args.gpu:
        gpu()
    if args.results:
        results()
