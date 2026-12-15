"""Falcor GPU check of empty half-segments of one unit voxel.

Run FitSingleCell.py first. No graphics window or training data required.
"""
import argparse
import json
import math

import numpy as np

from RenderPT import f, HERE, BUILD


WORK = BUILD / "Checkerboards/single-cell"
ELL, LIMIT = .32, 1.32


def experiment(p, distance=.35, shape=0, cuts=False, jitter=False):
    u0, u1, ratio, phi0, phi1 = p
    sigma1 = math.exp(ratio)
    return dict(left=[u0, 1., ELL, phi0], right=[u1*sigma1, sigma1, ELL, phi1],
                distance=distance, radius=min(.025, distance*.25), shape=shape,
                cuts=int(cuts), jitter=int(jitter))


def controls(fit):
    for key, row in fit["cases"].items():
        for jitter in (False, True):
            yield key+("_jitter" if jitter else ""), experiment(row["parameters"], jitter=jitter)
    # Smooth thin layers in the SAME cell. Their location is supplied, not fitted.
    for d in (.0875, .175, .35, .6, .8):
        for name, shape, a, b in (
                ("local", 1, 0., 0.), ("ramp", 1, LIMIT, -LIMIT),
                ("same", 2, LIMIT, LIMIT), ("opposite", 2, LIMIT, -LIMIT),
                ("pure_same", 2, math.pi/2, math.pi/2), ("pure_opposite", 2, math.pi/2, -math.pi/2)):
            yield f"{name}-{d:g}", experiment([0.,0.,0.,a,b], d, shape, True, True)
    for jitter in (False, True):
        yield "uncut"+("_jitter" if jitter else ""), experiment(
            [0.,0.,0.,LIMIT,-LIMIT], .35, 2, False, jitter)
    yield "opposite_fixed", experiment([0.,0.,0.,LIMIT,-LIMIT], .35, 2, True, False)


class Probe:
    def __init__(self, count, steps):
        self.device = f.Device(type=f.DeviceType.D3D12)
        self.passes = {}
        for name, n in (("trace", count), ("extinction", steps)):
            program = f.ComputePass(self.device, file=HERE/"SingleCell.cs.slang", cs_entry=name)
            flags = f.ResourceBindFlags
            buffer = self.device.create_structured_buffer(struct_size=16, element_count=n,
                       bind_flags=flags.ShaderResource | flags.UnorderedAccess)
            program.globals.samples = buffer
            self.passes[name] = program, buffer, n

    def run(self, name, params):
        program, buffer, n = self.passes[name]
        cb = program.globals.test
        cb.left, cb.right = f.float4(*params["left"]), f.float4(*params["right"])
        cb.distance = params["distance"]
        cb.radius = params["radius"]
        cb.shape = params["shape"]
        if name == "extinction":
            cb.steps = n
        else:
            cb.cuts = params["cuts"]
            cb.jitter = params["jitter"]
        program.execute(threads_x=n)
        rows = buffer.to_numpy().view(np.float32).reshape(n,4)
        if not np.isfinite(rows).all() or np.min(rows) < -1.e10:
            raise RuntimeError("Invalid readback or incomplete traversal")
        return rows


def moments(a, b, ab):
    return dict(T1=a, T2=b, T12=ab, cov=ab-a*b, both_blocked=1.-a-b+ab)


def measure(probe, params):
    t1, t2, start, end = probe.run("trace", params).T
    a, b = t1>1., t2>1.
    lattice = moments(a.mean(), b.mean(), (a&b).mean())
    # Entry, split and exit must be in air. Credit only an exclusive first
    # hit inside the corresponding target band, not an occupied boundary.
    half = .5*params["distance"]
    valid = (start > 0.) & (t2 > .5) & (end > 0.)
    localized = ((b & (np.abs(t1-(.5-half)) <= params["radius"])) |
                 (a & (np.abs(t2-(.5+half)) <= params["radius"])))
    lattice.update(clean_exclusive=(valid & (a^b)).mean(), localized=(valid & localized).mean(),
                   blocked=[(start<=0.).mean(),(t2==.5).mean(),(end<=0.).mean()])
    # Use independent groups of paths for an empirical standard error.
    av, bv = (v.reshape(16,-1).mean(1) for v in (a,b))
    cv = (a&b).reshape(16,-1).mean(1)-av*bv
    lattice["cov_se"] = cv.std(ddof=1)/4.
    hit = np.where(a, t2, t1)
    lattice["first_hit_bins"] = (np.histogram(hit, bins=200, range=(0.,1.))[0]/len(a)).tolist()
    tau = probe.run("extinction", params)[:,0].reshape(2,-1)
    ta, tb = np.exp(-tau.sum(axis=1,dtype=float))
    return dict(params=params, lattice=lattice, macro=moments(ta,tb,ta*tb))


def check(rows, fit, tol):
    for key, row in fit["cases"].items():
        for method in ("lattice","macro"):
            for metric in ("T1","T2","T12"):
                np.testing.assert_allclose(rows[key][method][metric], row[method][metric],
                                           atol=tol if method=="lattice" else .001)
    for row in rows.values():
        v = row["lattice"]
        np.testing.assert_allclose(sum(v["first_hit_bins"])+v["T12"],1.,atol=1.e-10)
    assert rows["C_balanced"]["lattice"]["cov"] > 0.
    assert rows["C_events"]["lattice"]["cov"] < 0.
    assert rows["C_events"]["lattice"]["localized"] < .01
    np.testing.assert_allclose(rows["opposite_fixed"]["lattice"]["T12"],
                               rows["opposite-0.35"]["lattice"]["T12"],atol=tol)
    for d in (.0875,.175,.35,.6,.8):
        for prefix in ("","pure_"):
            same, opposite = (rows[f"{prefix}{name}-{d:g}"] for name in ("same","opposite"))
            np.testing.assert_allclose(same["macro"]["T12"],opposite["macro"]["T12"], atol=1.e-5)
            for row in (same,opposite):
                v = row["lattice"]
                np.testing.assert_allclose([v["T1"],v["T2"]], .5, atol=tol)
                np.testing.assert_array_equal(v["blocked"], [0.]*3)
                np.testing.assert_allclose(row["macro"]["T12"], .25, atol=.002)
            assert same["lattice"]["cov"] > .15 and opposite["lattice"]["cov"] < -.14
            if prefix:
                np.testing.assert_allclose(opposite["lattice"]["localized"],1.,atol=1.e-4)
                np.testing.assert_allclose(same["lattice"]["cov"], .25, atol=tol)
        if d <= .35:
            assert rows[f"ramp-{d:g}"]["lattice"]["cov"] > .02
    assert rows["ramp-0.8"]["lattice"]["cov"] < -.1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=524288)
    parser.add_argument("--steps", type=int, default=32768, help="Macrofacet midpoint substeps over one cell")
    args = parser.parse_args()
    if min(args.paths,args.steps) < 4096 or args.paths%64 or args.steps%128:
        parser.error("Use at least 4096 paths/steps, multiples of 64 and 128 respectively.")
    fit = json.loads((WORK/"fit.json").read_text())
    probe = Probe(args.paths,args.steps)
    rows = {}
    for key, params in controls(fit):
        row = measure(probe,params)
        rows[key] = row
        v = row["lattice"]
        print(f"{key:<20}", *(f"{v[k]:.6f}" for k in ("T1","T2","T12","cov","localized")),
              "Macro", f"{row['macro']['T12']:.6f}", flush=True)
    result = dict(paths=args.paths, macro_steps=args.steps, ell=ELL, spacing=.16,
                  notes="Half visibility requires F>0 everywhere, including shared split. Macro integrates the directional hazard without an entrance factor. Shape 0 is the current cell, 1 and 2 supply subcell profiles.",
                  cases=rows)
    (WORK/"gpu.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    check(rows,fit,max(.005,3/math.sqrt(args.paths)))
    print("All checks passed.")


if __name__ == "__main__":
    main()
