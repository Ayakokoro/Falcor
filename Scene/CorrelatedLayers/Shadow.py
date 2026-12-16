"""Direct illumination with a half-open layer in front of an opaque backing.
Compare Falcor's Renewal+ and local extinction against independent numerical
references. Only the current hit value and gradient constrain a new GP ray.
"""
import argparse
import json
import math
import subprocess
import sys
import numpy as np
from Fields import OUT, HERE, SEED, RENDER_METHODS, falcor, field, renderer

ELL = 16
GAPS = (.125, .25, .5, 1., 2., 4., 8.)
ANGLES = (0., 5., 15., 30., 60.)


def backing(q):
    gap = round(ELL*q)
    z = np.full(gap+3, 8.)
    z[1], z[-2] = 0., -6.
    # The second intersection of the light ray and the front layer is
    # displaced by at most (gap+1)*tan(60 deg), inside the same object.
    return field(OUT/"fields"/f"shadow-{q:g}.gpis",
                 np.broadcast_to(z[::-1,None,None], (len(z),3,515)),
                 1., float(ELL), 1., (-257.,-1.,-float(len(z)-1)))


def rice(q, theta, normal):
    """Sharp ramps, exact conditional normal distributions at the two front minima.

    All slopes are >= 64 standard deviations on the steep ramps, even at 60 degrees.
    The chance of a reversed crossing or an excursion in the +8 plateau is negligible
    here. The same reduction is not valid for flat profiles or arbitrary objects.
    """
    from scipy.special import ndtr
    r, gx, gy, gz = normal
    tan = math.tan(math.radians(theta))

    def weight(B):
        nx, ny, nz = gx/ELL, gy/ELL, B + gz/ELL
        # Rice entry density in dr times Lambert cosine, lit by pi/cos(theta).
        return (np.maximum(nz/B, 0.)*np.maximum(nz+tan*nx,0.) /
                np.sqrt(nx*nx+ny*ny+nz*nz)) * ((r > -8.) & (r < B-8.))

    front = weight(8.).mean()
    rear = weight(14.)
    u = q + ((8.+r)/14.-1.)/ELL
    x = u*tan
    kp = np.exp(-.5*u*u)
    kl = np.exp(-.5*(u*u+x*x))
    mp = kp * (r+gz*u)
    ml = kl * (r+gz*u+gx*x)
    vp = np.maximum(0.,1.-kp**2*(1.+u*u))
    vl = np.maximum(0.,1.-kl**2*(1.+u*u+x*x))
    sp, sl = np.sqrt(vp), np.sqrt(vl)
    pp, pl = ndtr(mp/sp), ndtr(ml/sl)
    # A new segment is conditionally independent of the preceding samples
    # given the hit. Multiply conditional probabilities before integrating.
    return np.array([front+(rear*pp*pl).mean(),
                     front+.25*rear.mean(), front, (rear*pp).mean()])


def cpu(args, gaps, angles):
    from scipy.stats import qmc
    from scipy.special import ndtri
    stats = {}
    for repeat in range(args.repeats):
        u = qmc.Sobol(4, scramble=True, seed=SEED+repeat).random_base2(args.power)
        normal = ndtri(u.T.copy())
        for q in gaps:
            for theta in angles:
                stats.setdefault((q,theta), []).append(rice(q,theta,normal))
    table = []
    for (q,theta), reps in stats.items():
        a = np.array(reps)
        row = dict(q=q, theta=theta, samples=2**args.power*len(reps), repeats=len(reps))
        for i, name in enumerate(("renewal_plus","local","front","rear")):
            row[name] = float(a[:,i].mean())
            row[name+"_se"] = float(a[:,i].std(ddof=1)/np.sqrt(len(reps)))
        if abs(row["front"]+row["rear"]-1.) > .001:
            raise ValueError("Invalid projected weight for a white target")
        table.append(row)
        print(q,theta,*[round(row[k],6) for k in ("renewal_plus","local")],flush=True)
    (OUT/(args.tag+"-reference.json")).write_text(json.dumps(table, indent=2, allow_nan=False))


def gpu(args, gaps, angles):
    f = falcor()
    app = f.Testbed(width=args.size, height=args.size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(HERE/"Axial.pyscene")
    app.scene.camera.aspectRatio = 1.
    paths = [backing(q) for q in gaps]
    rows = []
    for method in args.methods:
        params = dict(sdfDirectOnly=True, sdfGroundEnabled=False, sdfFixedAlbedo=f.float3(1.,1.,1.))
        graph, gp = renderer(app, f, paths[0], method, params)
        for i, (q, path) in enumerate(zip(gaps, paths)):
            for theta in angles:
                t = math.radians(theta)
                scale = math.pi/math.cos(t)
                properties = dict(seed=SEED+i*5000, sdfSunDirection=f.float3(math.sin(t),0.,math.cos(t)),
                                  sdfSunIrradiance=f.float3(scale,scale,scale))
                if i and theta == angles[0]:
                    properties["sdfFile"] = str(path)
                gp.set_properties(properties)
                times = []
                if args.timing and theta in (0.,30.) and q in (.125,1.,4.):
                    from Benchmark import time_block
                    times = time_block(app,args.timing)
                    gp.set_properties({"seed":SEED+i*5000})
                means = []
                for _ in range(args.frames):
                    app.frame()
                    rgba = graph.get_output("GPIS.color").to_numpy().reshape(-1,4)
                    if not np.isfinite(rgba).all() or rgba[:,:3].max() > 2.01 or rgba[:,0].mean()<.1:
                        raise ValueError("Invalid direct-light sample")
                    means.append(float(rgba[:,0].mean(dtype=np.float64)))
                if len(set(means))==1:
                    raise ValueError("Repeated frame")
                avg = float(np.mean(means))
                se = float(np.std(means,ddof=1)/np.sqrt(len(means)))
                rows.append(dict(method=method, q=q, theta=theta, mean=avg, se=se,
                                 samples=args.size**2*args.frames, frames=means,ms=times))
                print(method, q, theta, round(avg,6), round(se,6),flush=True)
    return rows


def measure(args, gaps, angles):
    # Bound peak memory from shader variants and frame readbacks on Windows.
    if len(args.methods)>1:
        rows = []
        for method in args.methods:
            tag = args.tag + "-" + method
            cmd = [sys.executable, "-B", str(HERE/"Shadow.py"), "--part", "gpu", "--tag", tag,
                   "--size", str(args.size), "--frames", str(args.frames), "--timing", str(args.timing),
                   "--methods", method]
            if args.quick:
                cmd.append("--quick")
            subprocess.run(cmd, check=True)
            rows.extend(json.loads((OUT/(tag+".json")).read_text(encoding="utf8")))
    else:
        rows = gpu(args, gaps, angles)
    expected = {(m,q,theta) for m in args.methods for q in gaps for theta in angles}
    if len(rows)!=len(expected) or {(r["method"],r["q"],r["theta"]) for r in rows} != expected:
        raise ValueError("Incomplete direct-light measurements")
    (OUT/(args.tag+".json")).write_text(json.dumps(rows, indent=2, allow_nan=False),encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part",choices=["cpu","gpu","both"],default="both")
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--frames",type=int,default=16)
    p.add_argument("--power",type=int,default=16)
    p.add_argument("--repeats",type=int,default=8)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--timing",type=int,default=0)
    p.add_argument("--methods",nargs="+",choices=RENDER_METHODS,default=RENDER_METHODS)
    p.add_argument("--tag",default="shadow")
    a = p.parse_args()
    if min(a.size,a.power)<1 or min(a.frames,a.repeats)<2:
        p.error("Use at least two frames and two independent Sobol repeats.")
    OUT.mkdir(parents=True,exist_ok=True)
    gaps, angles = ((.125, 4.),(0.,30.)) if a.quick else (GAPS,ANGLES)
    if a.part!="gpu":
        cpu(a,gaps,angles)
    if a.part!="cpu":
        measure(a,gaps,angles)
