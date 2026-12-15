"""Split held-out beam covariance into footprint and fixed-ray terms, without retraining."""
import argparse
import json

import numpy as np
import torch as t

from FitJoint import JointField, OUT, visibility, summarize


def cross(x, y):
    """Unbiased product of expectations over independent antithetic pairs."""
    p = x.shape[-1]
    return (x.sum(-1)*y.sum(-1)-(x*y).sum(-1))/(p*(p-1))


def decompose(pred, ref, macro):
    # Tensor dimensions are beam, subray, independent pair, event.
    a, b, ab = pred.double().unbind(-1)
    if macro:
        # Deterministic exponential segment transmission on each fixed ray.
        independent = (a*b).mean((1, 2))
        pooled = a.mean((1, 2))*b.mean((1, 2))
        total = independent
    else:
        independent = cross(a, b).mean(1)
        pooled = cross(a.mean(1), b.mean(1))
        total = ab.mean((1, 2))
    latent = total-independent
    footprint = independent-pooled
    target = ref[:, 2]
    cov = target-ref[:, 0]*ref[:, 1]
    err = dict(latent_abs=latent.abs(), footprint_abs=footprint.abs(), latent=latent,
               footprint=footprint, total_abs=(footprint+latent).abs(), AB_mae=(total-target).abs(),
               AB_no_latent_mae=(independent-target).abs(), cov_mae=(footprint+latent-cov).abs(),
               cov_no_latent_mae=(footprint-cov).abs())
    for name in ("AB", "cov"):
        err[name+"_delta_no_latent"] = err[name+"_no_latent_mae"]-err[name+"_mae"]
    return err


@t.no_grad()
def analyze(n, pairs):
    work = OUT/str(n)
    field = JointField(work)
    with np.load(work/"joint-test.npz") as data:
        test = t.as_tensor(data["test"], device="cuda")
    centers = test[:, :, :3]*field.norm-1.
    air = field.interpolate(field.vol[:, 1:2], centers[None, None])[0].eq(0).all(1)
    test = test[air]
    if len(test) < 2:
        raise ValueError("Insufficient beams with vacuum splits")
    ref = visibility(1.-test[:, :, 6:]).double().mean(1)
    print(f"{n}: {len(test)} air-split bundles", flush=True)
    info = dict(beam_count=len(test), rays=test.size(1), pairs=pairs, beam_ids=air.nonzero().flatten().tolist(),
                selection="all subray midpoints have zero trilinear base sigma",
                mesh=summarize(dict(footprint_abs=(ref[:, 2]-ref[:, 0]*ref[:, 1]).abs())),
                metrics={}, paired={})
    measurements = {}
    rays = test.reshape(-1, 1, 8)
    for name in ("joint", "signed"):
        for i, param in enumerate(("mean", "sigma", "phase")):
            if name == "joint" and param == "phase":
                field.vol[0, i].zero_()
            else:
                grid = np.fromfile(work/name/(param+".f32"), "<f4").reshape(field.shape)
                field.vol[0, i].copy_(t.from_numpy(grid)/(field.s0 if i < 2 else 1.))
        assert field.interpolate(field.vol[:, 1:2], centers[air][None, None])[0].eq(0).all()
        for macro in (False, True):
            method = "macro" if macro else "lattice"
            label = f"{method}_{name}"
            if macro:
                pred = t.cat([field.macro(g) for g in rays.split(512)])[:, None, :]
            else:
                rng = t.Generator(device="cuda").manual_seed(55773)
                pred = t.cat([field.sample(g, pairs, rng) for g in rays.split(max(1, 8192//pairs))])
            pred = pred.reshape(*test.shape[:2], -1, 3)
            err = decompose(pred, ref, macro)
            stats = summarize(err)
            info["metrics"][label] = stats
            if not macro:
                # Absolute errors include Monte Carlo noise. Splitting independent
                # pairs quantifies its scale without another integration.
                u = decompose(pred[:, :, :pairs//2], ref, False)
                v = decompose(pred[:, :, pairs//2:], ref, False)
                info[label+"_latent_noise_rms"] = (.5*(u["latent"]-v["latent"])).square().mean().sqrt().item()
            print(label, {k: round(row["mean"], 7) for k, row in stats.items()}, flush=True)
            for key in (f"lattice_{name}", f"{method}_joint"):
                if key in measurements:
                    info["paired"][label+"_minus_"+key] = summarize(err, measurements[key])
            measurements[label] = err
    (work/"joint-decomposition.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--pairs", type=int, default=64)
    args = parser.parse_args()
    if args.pairs < 4 or args.pairs % 2:
        parser.error("Use at least four pairs and an even count")
    t.set_num_threads(4)
    for size in args.size:
        analyze(size, args.pairs)
