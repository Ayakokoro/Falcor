"""Match two-segment visibility on parallel, offset rays. Run after BakeGPIS.py.

Both fits start at refined. The signed fit adds a trilinear phase field with
one independent standard normal shared along each ray. No camera training data.
"""
import argparse
import json
import math
import shutil
import sys
import time

import numpy as np
import torch as t

from BakeGPIS import HERE, OUT, ROTATION, BOARDS, hits

sys.path.insert(0, str(HERE.parent/"isBayCedar"))
from FitVisibility import Canopy, score


def beams(info, count, rays, seed, half, boards=BOARDS, parity=(0, 0)):
    """Aim at panel rectangles including holes, never condition on tile hits."""
    rng = np.random.default_rng(seed)
    h = info["voxel_size"]
    panels, normals = [], []
    n = count*4
    for _, _, base, side, normal in boards:
        nx, _, nz = normal
        y = rng.uniform(max(0, base[1]), base[1]+side, n)
        p = base + rng.uniform(-side/2, side/2, (n, 1))*[nz, 0, -nx]
        p[:, 1] = y
        panels.append(p)
        normals.append(normal)
    if abs(np.dot(*normals)) > .5:
        # Independent point pairs on nearly parallel panels give mostly
        # grazing rays and undersample the intersection line. Anchor on a
        # random rectangle instead. Keep both directions and edge misses.
        anchor = rng.integers(0, 2, size=count)
        c = np.where(anchor[:, None], panels[1][:count], panels[0][:count])
        directions = []
        remaining = count
        while remaining:
            d = rng.normal(size=(max(2*remaining, 64), 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            keep = np.min(np.abs(d @ np.array(normals).T), axis=1) >= .35
            directions.append(d[keep][:remaining])
            remaining -= len(directions[-1])
        d = np.concatenate(directions)
    else:
        # Retain the original wide-angle panel sampling and random sequence.
        d = panels[1]-panels[0]
        d /= np.linalg.norm(d, axis=1)[:, None]
        d *= rng.choice([-1., 1.], (n, 1))
        ids = np.flatnonzero(np.min(np.abs(d @ np.array(normals).T), axis=1) >= .35)[:count]
        if len(ids) < count:
            raise ValueError("Not enough non-grazing pairs")
        d = d[ids]
        c = (panels[0][ids]+panels[1][ids])*.5
    u = np.cross(d, [0, 1, 0])
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(d, u)
    width = rng.uniform(.6, 2., (count, 1, 1))*h
    offset = rng.triangular(-1., 0., 1., (count, rays, 2))*width
    p = c[:, None, :] + offset[:, :, :1]*u[:, None] + offset[:, :, 1:]*v[:, None]
    p = p.reshape(-1, 3)
    d = np.repeat(d, rays, axis=0)
    # Split each chord at the midpoint between the two *planes*, not surfaces.
    crossings = np.array([((base-p) @ normal)/(d @ normal) for _, _, base, _, normal in boards])
    if np.max(np.ptp(crossings, axis=0)) >= 2*half*h:
        raise ValueError("Extend the chord to include both panel planes")
    p += d*crossings.mean(axis=0)[:, None]
    flags = hits(p, d, half*h/4., boards, parity)  # hits() expects a half-length of 4 voxel widths.
    p = (p @ ROTATION.T-info["origin"])/h
    raw = np.column_stack((p, d @ ROTATION.T, flags)).reshape(count, rays, 8)
    return t.as_tensor(raw, device="cuda", dtype=t.float32)


def events(x):
    a, b, ab = x.unbind(-1)
    return t.stack((ab, a-ab, b-ab, 1.-a-b+ab), -1)


def visibility(v):
    a, b = v.unbind(-1)
    return t.stack((a, b, a*b), -1)


class JointField(Canopy):
    def __init__(self, work):
        super().__init__(work/"base")
        self.info = json.loads((self.base/"field.json").read_text())
        self.half = 8 + 3*self.info["resolution"]//4
        steps = round(2*self.half/self.spacing)
        self.t = t.arange(-steps, steps+1, device="cuda")*(self.spacing*.5)
        support = math.ceil(steps*.5 + 3*self.ell/self.spacing)
        lattice = t.arange(-support, support+1, device="cuda")*self.spacing
        r = ((self.t[:, None]-lattice[None, :])/self.ell).abs()
        blend = ((3.-r)*2.).clamp(0, 1)
        w = t.exp(-r.square())*blend.square()*(3.-2.*blend)
        w = w/w.norm(dim=1, keepdim=True)
        self.b = w.sum(1)/math.sqrt(len(lattice))
        self.P = (w-w.mean(1, keepdim=True)).T.contiguous()
        self.vol = t.cat((self.vol.detach(), t.zeros_like(self.vol[:, :1])), 1).requires_grad_(True)
        init = []
        for name in ("mean", "sigma"):
            x = np.fromfile(work/"refined"/(name+".f32"), "<f4")[self.index]
            init.append(t.as_tensor(x, device="cuda")/self.s0)
        self.init = t.stack((init[0]-self.u0, init[1].log(), t.zeros_like(init[1])))

    def params(self, update):
        return t.stack((self.u0+update[0], update[1].exp(), update[2]))

    @t.no_grad()
    def write(self, params):
        self.vol.view(3, -1)[:, self.active] = params

    @t.no_grad()
    def save(self, work, variant, update):
        dest = work/variant
        dest.mkdir(exist_ok=True)
        params = self.params(update).cpu().numpy()
        for name, val in zip(("mean", "sigma"), params[:2]):
            data = np.fromfile(self.base/(name+".f32"), "<f4")
            data[self.index] = val*self.s0
            data.tofile(dest/(name+".f32"))
        if variant == "signed":
            phase = np.zeros(self.shape, "<f4")
            phase.flat[self.index] = params[2]
            phase.tofile(dest/"phase.f32")
        shutil.copyfile(self.base/"albedo.f32", dest/"albedo.f32")

    def sample(self, group, pairs, rng):
        rays = group.flatten(0, 1)
        m, s, phi = self.interpolate(self.vol, self.coords(rays))
        # Integrate out the positive constant direction of the local lattice;
        # never integrate Z using a monotonicity assumption. |phi| < pi/2.
        # Conditional threshold = (mu/sigma + sin(phi) Z)/(b cos(phi)) + P xi/b.
        xi = t.randn(len(rays), pairs, len(self.P)+1, device="cuda", generator=rng)
        residual = xi[:, :, :-1] @ self.P
        noise = (residual + phi.tan()[:, None]*xi[:, :, -1:])/self.b
        center = (m/(s.clamp_min(1.e-4)*phi.cos()*self.b))[:, None]
        mid = len(self.t)//2

        def cdf(x):
            a = x[:, :, :mid+1].min(2).values
            b = x[:, :, mid:].min(2).values
            return t.special.ndtr(t.stack((a, b, t.minimum(a, b)), -1))

        pred = (cdf(center+noise)+cdf(center-noise))*.5
        return pred.reshape(*group.shape[:2], pairs, 3).mean(1)

    @t.no_grad()
    def macro(self, group):
        # Directional Macrofacet proxy. Difference mu,sigma,phase across each
        # .02h substep and evaluate the hazard at its center. The GPU renderer
        # instead has exact trilinear derivatives and voxel-aligned steps.
        rays = group.flatten(0, 1)
        steps = len(self.t)*2-2
        ts = t.linspace(-self.half, self.half, 2*steps+1, device="cuda")
        coord = rays[:, None, :3]+ts[None, :, None]*rays[:, None, 3:6]
        m, s, phi = self.interpolate(self.vol, (coord*self.norm-1.)[None, None])

        def mid(x):
            return (x[:, :-1]+x[:, 1:])*.5

        dt = self.half/steps
        sd = mid(s).clamp_min(1.e-5)
        z = (mid(m)/sd).clamp(-10., 10.)
        dz = (m.diff()-z*s.diff())/(sd*dt)
        q = t.hypot(mid(phi).cos()/self.ell, phi.diff()/dt)
        u = -dz/q

        def pdf(x):
            return (-.5*x.square()).exp()/math.sqrt(2*math.pi)

        tau = dt*q*(pdf(u)+u*t.special.ndtr(u)).clamp_min(0.)*pdf(z)/t.special.ndtr(z).clamp_min(1.e-12)
        ab = t.exp(-tau.reshape(*group.shape[:2], 2, steps).sum(-1))
        return visibility(ab).mean(1)

def errors(pred, target):
    def covariance(x):
        return x[:, 2]-x[:, 0]*x[:, 1]

    a, b, ab = (pred-target).abs().T
    c = covariance(target)
    mixed = (c.abs() >= .05)
    valid = target[:, 0] >= .125
    cond = pred[:, 2]/pred[:, 0].clip(1.e-8)-target[:, 2]/target[:, 0].clip(1.e-8)
    return dict(A_mae=a, B_mae=b, AB_mae=ab, AB_mse=ab.square(),
                cov_mae=(covariance(pred)-c).abs(), mixed_AB_mae=ab[mixed],
                mixed_cov_mae=(covariance(pred)-c).abs()[mixed], conditional_mae=cond[valid].abs(),
                four_probability_sum_mse=(events(pred)-events(target)).square().sum(1))


def summarize(err, baseline=None):
    stats = {}
    for key, x in err.items():
        if baseline is not None:
            x = x-baseline[key]
        if len(x) >= 2:
            stats[key] = dict(n=len(x), mean=x.mean().item(), se=(x.std()/math.sqrt(len(x))).item())
    return stats


@t.no_grad()
def evaluate(field, data, pairs, macro=False):
    rng = t.Generator(device="cuda").manual_seed(91481)
    pred = []
    for group in data.split(max(1, 8192//(pairs*data.size(1)))):
        pred.append(field.macro(group) if macro else field.sample(group, pairs, rng).mean(1))
    return t.cat(pred)


def train(field, train_set, validation, variant, args):
    signed = variant == "signed"
    rng = t.Generator(device="cuda").manual_seed(32957)
    delta = t.zeros_like(field.init)
    # The cross-covariance is quadratic at phase=0. Start with weak random
    # perturbations without supplying the layer identity or preferred signs.
    if signed:
        delta[2].normal_(0, .23, generator=t.Generator(device="cuda").manual_seed(14831))
    delta.requires_grad_()
    optimizer = t.optim.Adam([delta], lr=.035)
    target = events(visibility(1.-validation[:, :, 6:]).mean(1))
    best = None
    history = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        optimizer.param_groups[0]["lr"] = .05*(.8**epoch)
        order = t.randperm(len(train_set), device="cuda", generator=rng)
        for ids in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            params = field.params(field.init+delta)
            field.write(params)
            g = t.zeros_like(params)
            for sub in ids.split(64):
                group = train_set[sub]
                pred = field.sample(group, 4, rng)
                truth = visibility(1.-group[:, :, 6:]).mean(1)
                # Four-state beam loss with independent antithetic pairs.
                obj = score(events(pred), events(truth)).sum()/len(ids)
                grad, = t.autograd.grad(obj, field.vol)
                g += grad.view(3, -1)[:, field.active]
            if not signed:
                g[2].zero_()
            # Anchor the local geometry solution and avoid drift in unobserved nodes.
            ((g*params).sum()+.006*delta[:2].square().mean()+.0005*delta[2].square().mean()).backward()
            optimizer.step()
            with t.no_grad():
                delta[0].clamp_(-1., 1.)
                delta[1].clamp_(-.7, .5)
                delta[2].clamp_(-1.32, 1.32)
        update = field.init+delta.detach()
        field.write(field.params(update))
        val = events(evaluate(field, validation, 8))
        loss = (val-target).square().sum(1).mean().item()
        if not math.isfinite(loss):
            raise FloatingPointError("Invalid validation score")
        history.append(loss)
        if best is None or loss < best[0]:
            best = loss, epoch+1, update
        print(f"{variant} epoch {epoch+1} four-state validation {loss:.6f} after {time.perf_counter()-start:.1f}s",
              flush=True)
    return best[2], dict(validation=history, selected=best[1], seconds=time.perf_counter()-start)


def run(size, args, root=OUT, boards=BOARDS, parity=(0, 0)):
    work = root/str(size)
    field = JointField(work)
    count = args.beams or (12288 if size == 16 else 32768)
    print(f"{size}, half-length {field.half}h, {count} training bundles", flush=True)
    datasets = [beams(field.info, n, k, seed, field.half, boards, parity)
                for n, k, seed in ((count, 8, 5172), (512, 16, 78377), (1024, 24, 18260))]
    train_set, validation, test = datasets
    target = visibility(1.-test[:, :, 6:]).mean(1)
    result = dict(half_length_in_h=field.half, train=count, validation=len(validation), test=len(test),
                  test_rays=test.size(1), pairs=16, covariance_subset="abs(target covariance) >= .05",
                  conditional_subset="target T_A >= .125", metrics={}, paired={})
    measurements = {}
    arrays = dict(test=test.cpu().numpy(), target=target.cpu().numpy())
    for variant in ("refined", "joint", "signed"):
        if variant == "refined":
            update, stats = field.init, {}
        else:
            update, stats = train(field, train_set, validation, variant, args)
        field.write(field.params(update))
        for method in ("lattice", "macro"):
            label = f"{method}_{variant}"
            pred = evaluate(field, test, 16, macro=(method == "macro"))
            arrays[label] = pred.cpu().numpy()
            err = errors(pred, target)
            result["metrics"][label] = summarize(err)
            row = result["metrics"][label]
            print(f"{label} AB MAE {row['AB_mae']['mean']:.6f}, covariance MAE {row['cov_mae']['mean']:.6f}",
                  flush=True)
            for ref in (f"lattice_{variant}", f"{method}_joint", f"{method}_refined"):
                if ref in measurements:
                    result["paired"][label+"_minus_"+ref] = summarize(err, measurements[ref])
            measurements[label] = err
        if variant != "refined":
            stats.update(train=count, train_rays=train_set.size(1),
                         phase_rms=update[2].square().mean().sqrt().item(),
                         phase_range=[update[2].min().item(), update[2].max().item()],
                         test={m: result["metrics"][f"{m}_{variant}"] for m in ("lattice", "macro")})
            field.save(work, variant, update)
            (work/variant/"fit.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
            print(f"Wrote {work/variant}", flush=True)
    np.savez(work/"joint-test.npz", **arrays)
    (work/"joint-test.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--beams", type=int, help="Override the training bundle count")
    args = parser.parse_args()
    if args.epochs < 1 or (args.beams is not None and args.beams < 1):
        parser.error("Use positive epochs and beam counts")
    t.set_num_threads(4)
    for n in args.size:
        run(n, args)
