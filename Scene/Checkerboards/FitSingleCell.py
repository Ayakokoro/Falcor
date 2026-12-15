"""Search for complementary visibility on one axis-aligned chord in a single cell.

This is a relaxed parameter search, not a global optimum certificate. The two
closed half-chords share the midpoint, as in FitJoint. A point inside the object
counts as blocked, even when the ray starts there. Training integrates the
constant direction of the local Gaussian coefficients analytically. Evaluation
draws fresh coefficients and directly tests the field.
"""
import argparse
import json
import math
from pathlib import Path

import torch as t


OUT = Path(__file__).resolve().parents[2]/"build/Checkerboards/single-cell"
ELL, DELTA, LIMIT = .32, .16, 1.32
STARTS = 16
DEVICE = "cuda" if t.cuda.is_available() else "cpu"
CASES = ["B_events", "C_events", "B_balanced", "C_balanced"]


def lattice(x):
    centers = .5+DELTA*t.arange(-10, 11, device=x.device)
    r = (x[:, None]-centers)/ELL
    f = ((3-r.abs())*2).clamp(0, 1)
    w = (-r.square()).exp()*f.square()*(3.-2.*f)
    return w/w.norm(dim=-1, keepdim=True)


def parameters(p, x):
    # u0=mu0/sigma0, u1=mu1/sigma1, r=log(sigma1/sigma0).
    # Overall scale of the field is immaterial. Fix sigma0=1.
    a, b, r, f, g = p[..., None].unbind(1)
    w = r.exp()*x
    return ((1.-x)*a+w*b)/(1.-x+w), (1.-x)*f+x*g


def objective(a, b, ab):
    loss = ab.square()+(a-ab-.5).square()+(b-ab-.5).square()+(1.-a-b+ab).square()
    penalty = 50*((a-.5).square()+(b-.5).square())
    return t.where(t.arange(len(a), device=a.device) < 2*STARTS, loss, ab-a*b+penalty)


def normals(seed, n):
    u = t.quasirandom.SobolEngine(22, scramble=True, seed=seed).draw(n).to(DEVICE)
    return t.special.ndtri(u.clamp(1.e-7, 1.-1.e-7))


def train():
    t.manual_seed(7319)
    p = t.rand(4, STARTS, 5, device=DEVICE)*2-1
    p[:, :, :2] += .55
    p[:, :, 2] *= 2.
    p[:, :, 3:] *= LIMIT
    p[:, 0] = t.tensor([.6, .6, 0., 0., 0.], device=DEVICE)
    p[:, 1] = t.tensor([.6, .6, 0., LIMIT, -LIMIT], device=DEVICE)
    p[:, 2:6, 3:] = t.tensor([LIMIT, -LIMIT], device=DEVICE)
    p[::2, :, 3:] = 0.
    p = p.reshape(-1, 5).requires_grad_(True)
    mask = t.arange(len(p), device=DEVICE)//STARTS % 2
    for stage, (nodes, samples, steps, rate) in enumerate([(33, 1024, 100, .065), (65, 4096, 90, .022)]):
        x = t.linspace(0., 1., nodes, device=DEVICE)
        w = lattice(x)
        c = w.sum(1)/math.sqrt(w.shape[1])
        xi = normals(193+stage, samples//2)
        xi = t.cat((xi, -xi))
        local = xi[:, :-1] @ (w-w.mean(1, keepdim=True)).T
        opt = t.optim.Adam([p], lr=rate)
        for step in range(steps):
            opt.param_groups[0]["lr"] = rate*(1.-.95*step/steps)
            opt.zero_grad(set_to_none=True)
            u, phi = parameters(p, x)
            threshold = (local+(u/phi.cos())[:, None]+phi.tan()[:, None]*xi[:, -1:])/c
            a = threshold[:, :, :nodes//2+1].min(-1).values
            b = threshold[:, :, nodes//2:].min(-1).values
            pred = t.special.ndtr(t.stack((a, b, t.minimum(a, b)))).mean(-1)
            loss = objective(*pred)
            loss.sum().backward()
            opt.step()
            with t.no_grad():
                p[:, :2].clamp_(-4., 4.)
                p[:, 2].clamp_(-3., 3.)
                p[:, 3:].clamp_(-LIMIT, LIMIT).mul_(mask[:, None])
        print("stage", stage, loss.detach().view(4, STARTS).min(1).values.tolist(), flush=True)
    with t.no_grad():
        best = loss.view(4, STARTS).argmin(1)+t.arange(4, device=DEVICE)*STARTS
        return p[best].double()


def probabilities(a, b, ab):
    return dict(T1=a, T2=b, T12=ab, cov=ab-a*b, both_blocked=1-a-b+ab,
                event_loss=ab**2+(a-ab-.5)**2+(b-ab-.5)**2+(1-a-b+ab)**2)


def macro(p):
    n = 8192
    x = (t.arange(n, dtype=p.dtype, device=p.device)+.5)/n
    u, phi = parameters(p, x)
    a, b, r, f, g = p[..., None].unbind(1)
    du = (b-a)*r.exp()/(1-x+x*r.exp()).square()
    q = t.hypot(phi.cos()/ELL, g-f)
    y = -du/q
    def pdf(v):
        return (-.5*v.square()).exp()/math.sqrt(2*math.pi)
    rate = q*(pdf(y)+y*t.special.ndtr(y))*pdf(u)/t.special.ndtr(u)
    trans = (-rate.view(len(p), 2, -1).sum(-1)/n).exp()
    return [probabilities(a, b, a*b) for a, b in trans.tolist()]


@t.no_grad()
def validate(p):
    x = t.linspace(0., 1., 257, device=DEVICE)
    w = lattice(x)
    u, phi = parameters(p.float(), x)
    layers = t.tensor([.325, .675], dtype=p.dtype, device=DEVICE)
    _, phase = parameters(p, layers)
    r = lattice(layers)
    corr = (r[0]@r[1])*phase.cos().prod(-1)+phase.sin().prod(-1)
    accum = []
    # Eight independently scrambled Sobol batches for held-out uncertainties.
    for seed in range(801, 809):
        xi = normals(seed, 32768)
        field = u[:, None]+phi.cos()[:, None]*(xi[:, :-1]@w.T)+phi.sin()[:, None]*xi[:, -1:]
        blocked = field <= 0.
        a, b = ~blocked[:, :, :129].any(2), ~blocked[:, :, 128:].any(2)
        a2, b2 = ~blocked[:, :, :129:2].any(2), ~blocked[:, :, 128::2].any(2)
        events = t.stack((a, b, a&b, blocked[:, :, 0], blocked[:, :, 128], blocked[:, :, -1],
                          a2&b2, (a^b)&~blocked[:, :, [0, 128, 256]].any(2)), 2)
        accum.append(events.double().mean(1))
    values = t.stack(accum)
    test = values.mean(0).tolist()
    covs = values[:, :, 2]-values[:, :, 0]*values[:, :, 1]
    se = covs.std(0)/math.sqrt(len(accum))
    rows = {}
    for i, (label, params, baseline) in enumerate(zip(CASES, p.tolist(), macro(p))):
        a, b, ab, start, mid, end, low, clean = test[i]
        rows[label] = dict(parameters=params, lattice=probabilities(a, b, ab), macro=baseline,
                           cov_se=se[i].item(), point_corr=corr[i].item(), blocked=[start, mid, end],
                           clean_exclusive=clean, step_halving_T12_change=ab-low)
        print(label, rows[label], flush=True)
    return rows


@t.no_grad()
def validate_clean():
    """Diagnose boundary occupancy versus genuine interior crossings.

    This intentionally reads the archived search parameters. No optimization
    or selection is performed on this second independently scrambled test.
    """
    rows = json.loads((OUT/"fit.json").read_text())["cases"]
    p = t.tensor([rows[k]["parameters"] for k in CASES], device=DEVICE)
    x = t.linspace(0., 1., 513, device=DEVICE)
    w = lattice(x)
    u, phi = parameters(p, x)
    counts = []
    for seed in range(1701, 1717):
        xi = normals(seed, 16384)
        field = u[:, None]+phi.cos()[:, None]*(xi[:, :-1]@w.T)+phi.sin()[:, None]*xi[:, -1:]
        blocked = field <= 0.
        a, b = ~blocked[:, :, :257].any(2), ~blocked[:, :, 256:].any(2)
        clean = ~blocked[:, :, [0, 256, 512]].any(2)
        crossing = ~blocked[:, :, :-1] & blocked[:, :, 1:]
        ca, cb = ~crossing[:, :, :256].any(2), ~crossing[:, :, 256:].any(2)
        events = t.stack((clean, clean&a, clean&b, clean&a&b, clean&(a^b), a^b, ca, cb, ca&cb), 2)
        counts.append(events.double().mean(1))
    result = dict(validation="16 independent Sobol scrambles, 16384 paths each, 513 positions per path",
                  clean="All three boundary locations 0, 0.5, 1 in air. Conditioning changes the law.",
                  crossing_only="Counts positive to nonpositive sign transitions. Already-inside starts are not automatically blocked.",
                  cases={})
    for label, row in zip(CASES, t.stack(counts).mean(0).tolist()):
        clean, a, b, ab, exclusive, total, ca, cb, cab = row
        result["cases"][label] = dict(clean_fraction=clean, clean_exclusive_absolute=exclusive,
                                       clean_fraction_among_exclusive=exclusive/total,
                                       conditioned_on_clean=probabilities(a/clean, b/clean, ab/clean),
                                       crossing_only=probabilities(ca, cb, cab),
                                       macro=rows[label]["macro"])
        print(label, result["cases"][label], flush=True)
    (OUT/"fit-clean.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def search():
    rows = validate(train())
    report = dict(ell=ELL, delta=DELTA, half_split=.5, layers=[.325, .675], starts=STARTS,
                  parameter_order=["u0", "u1", "log_sigma_ratio", "phi0", "phi1"],
                  upper_bounds=[4., 4., 3., LIMIT, LIMIT], lower_bounds="negative of upper_bounds",
                  training="events minimizes squared 4-state residual. balanced minimizes covariance plus 50 times squared marginal errors.",
                  validation="8 independent Sobol scrambles, 32768 paths each, 257 samples along t, no conditioning on start state.",
                  blocked="F <= 0 at t=0, 0.5, 1", clean_exclusive="exactly one blocked half with all three boundary points in air",
                  macro="integrated hazard over the same parameters, 8192 midpoint steps, no entrance factor",
                  cases=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"fit.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    t.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true", help="Only test archived parameters in fit.json.")
    if not parser.parse_args().clean:
        search()
    validate_clean()
