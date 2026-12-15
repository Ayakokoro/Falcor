"""Compare A/B local extinction and C/D shared GP visibility on fresh mesh chords.

The held-out file contains two rays per node and is distinct from chords32.f32.
Use the original 101-point visibility surrogate, not a GPU renderer timing test.
The C and D first-event laws coincide by construction. No normal is sampled here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch as t

from FitJointNormal import JointCanopy, generator, normal_data
from FitVisibility import DEFAULT, load_chords, score
from MixtureCanopy import MixtureCanopy
from TestJointNormal import VIS_SEED, paired_delta


ROOT = DEFAULT.parent
STEPS = 100
HALF = STEPS // 2
DT = 8. / STEPS
ORDER = ('transmission', 'full_brier', 'cdf_brier', 'weighted_score',
         'half1_transmission', 'half2_transmission', 'half1_brier', 'half2_brier')
CONTROLS = ('independent', 'outside_midpoint', 'outside_midpoint_same_component')
WIDTHS = (.25, DT, .04)


def reference(rays, depth):
    # The sidecar contains signed t/h from the midpoint. Misses are right-censored.
    end = t.arange(1, STEPS+1, device=rays.device) * DT - 4.
    hit = rays[:, 6:8].sum(1) > 0
    prefix = (~hit[:, None] | (depth[:, None] > end)).float()
    return t.cat((prefix, 1. - rays[:, 7:8]), dim=1)


def local_samples(model, rays, width):
    tau = model.optical_depth(rays, width=width)
    if tau.shape != (len(rays), round(8. / width), 2):
        raise ValueError('Expected one A/B optical thickness per step')
    prefix = (-tau.cumsum(1)).exp()
    back = (-tau[:, tau.shape[1]//2:].sum(1, keepdim=True)).exp()
    return t.cat((prefix, back), dim=1)


def gp_prefix(field, rays, seed, pairs):
    # Reuse the same residuals and integrated constant coordinate on every
    # prefix of a chord. Maximal support and the two endpoints stay fixed.
    x, _ = field.thresholds(rays, pairs, generator(seed))
    prefix = x.cummin(1).values[:, 1:]
    back = x[:, HALF:].amin(1, keepdim=True)
    p = t.special.ndtr(t.cat((prefix, back), dim=1))
    return p.view(2, len(rays), pairs, STEPS+1).mean(0)


def gp_samples(model, rays, seed, pairs):
    def reconnect(v):
        # E[T1] E[T2] needs independent noise. Group disjoint pairs, averaging
        # the two cross products within each group. Groups are independent, so
        # score() can also estimate the square of this product without MC bias.
        a = v[:, :, HALF-1].reshape(len(rays), -1, 2)
        b = v[:, :, -1].reshape_as(a)
        return (a*b.flip(2)).mean(2)

    f, g = model.components
    c1 = gp_prefix(f, rays, seed, pairs)
    c2 = gp_prefix(g, rays, seed, pairs)
    samples = t.lerp(c2, c1, model.probability)
    independent = reconnect(samples)
    same_component = t.lerp(reconnect(c2), reconnect(c1), model.probability)
    # Both half-success events imply F(mid)>0. Divide out the duplicated
    # endpoint event to isolate dependence beyond a known exterior midpoint.
    # In the shared fit its exact marginal is common to both components.
    p = (rays[:, :3]*f.norm-1.)[None, None, :, None]
    m, s = f.interpolate(f.vol[:, :2], p)
    exterior = t.special.ndtr(m / s.clamp_min(1.e-4))
    return samples, (independent, independent / exterior, same_component / exterior)


def metrics(samples, target):
    if samples.ndim == 3:
        err = score(samples, target)
        pred = samples.mean(1)
    else:
        pred = samples
        err = (pred-target).square()
    a, b, c = err[:, HALF-1], err[:, -1], err[:, STEPS-1]
    row = t.stack((pred[:, STEPS-1], c, err[:, :STEPS].mean(1), .25*(a+b+2*c),
                   pred[:, HALF-1], pred[:, -1], a, b), dim=1)
    return row, pred[:, :STEPS], err[:, :STEPS]


def distance_stats(curve, mesh):
    # Aggregate conditional-on-hit histogram on (0,8h], binned at 0.08h.
    # Any initial inside mass is included in the first bin on the all-ray set.
    def hist(s):
        return -np.diff(np.r_[1., s]) / (1.-s[-1])
    a, b = hist(curve), hist(mesh)
    return dict(hit_distance_w1_h=float(np.abs(np.cumsum(a-b)).sum()*DT),
                hit_distance_tv=float(np.abs(a-b).sum()*.5),
                hit_distance_mean_h=float((a*(np.arange(STEPS)+.5)).sum()*DT))


def summarize(arrays, curves, selected, nodes, sectors):
    ids = nodes[selected]
    out = dict(count=len(ids), nodes=len(np.unique(ids)), paired={}, directions={})
    mesh = curves['mesh'][0]/len(ids)
    values = {}
    for name in curves:
        values[name] = dict(zip(ORDER, arrays[name][selected].T))
        s, loss = curves[name]/len(ids)
        if np.diff(s).max() > 1.e-6 or s.min() < -1.e-6 or s.max() > 1.000001:
            raise ValueError('Survival must decrease from 1')
        out[name] = {k: float(v.mean()) for k, v in values[name].items()}
        out[name].update(distance_stats(s, mesh), prefix_t=s.tolist(), prefix_brier=loss.tolist())
    for key, control in zip(CONTROLS, arrays['gp_controls'][selected].T.reshape(len(CONTROLS), 2, -1)):
        value, brier = control
        out[key] = dict(transmission=float(value.mean()), full_brier=float(brier.mean()),
                        gap_to_gp=float((value-values['C']['transmission']).mean()),
                        brier_minus_gp=paired_delta(brier, values['C']['full_brier'], ids))
    for a, b in (('B', 'A'), ('C', 'A'), ('C', 'B'), ('GP_VIS', 'A'), ('GP_VIS', 'B')):
        out['paired'][a+'-'+b] = {k: paired_delta(values[a][k], values[b][k], ids)
                                   for k in ('full_brier', 'cdf_brier', 'weighted_score')}
    for k, label in enumerate(('+X', '-X', '+Y', '-Y', '+Z', '-Z')):
        keep = sectors[selected] == k
        if keep.any():
            out['directions'][label] = dict(count=int(keep.sum()), **{
                name: {key: float(v[key][keep].mean()) for key in ('transmission', 'full_brier')}
                for name, v in values.items()})
    out['D'] = out['C']
    out['integration'] = {}
    for width, res in zip(WIDTHS, arrays['quadrature'][selected].transpose(1, 3, 0, 2)):
        out['integration'][str(width)] = {name: dict(
            half1_brier=float(err[:, 0].mean()), full_brier=float(err[:, 1].mean()),
            GP_VIS_minus_local=paired_delta(values['GP_VIS']['full_brier'], err[:, 1], ids))
            for name, err in zip(('A', 'B'), res)}
    return out


@t.no_grad()
def run(args):
    from FitLocalVisibility import LocalModel
    t.set_num_threads(4)
    base = ROOT/'visibility-fit-196'
    data = ROOT/'joint-normal-196'
    model = MixtureCanopy(base/'base', 2., 'shared')
    # Extra visibility-only control uses the original short isotropic kernel.
    f = JointCanopy(base/'base')
    f.write(f.params(f.warm_start(base/'full/fitted')))
    test = data/'test.f32'
    rays, part1, part2 = load_chords(test, model, args.batch)
    per_node = len(rays)//f.count
    if per_node != 2 or test.samefile(data/'chords32.f32'):
        raise ValueError('Expected independent test chords')
    ids = t.cat((part1, part2)).sort().values
    sidecar = data/'test-normals.f32'
    _, outside = normal_data(f, sidecar, rays, ids, args.batch)
    mask = t.zeros(len(rays), dtype=t.bool, device=rays.device)
    mask[outside] = True
    depth = t.from_numpy(np.fromfile(sidecar, dtype='<f4').reshape(-1,4)[:, 3].copy()).to(rays.device)
    model.write(model.params(model.warm_start(ROOT/'mixture-196/shared/fitted')))
    local = LocalModel.load(args.work/'local', f.shape)
    if args.limit:
        ids = ids[:args.limit]
    subsets = {'outside': mask[ids], 'all': t.ones_like(ids, dtype=t.bool)}
    nodes = ids.cpu().numpy()//per_node
    d = rays[ids, 3:6].cpu().numpy()
    axis = np.abs(d).argmax(1)
    sectors = axis*2+(d[np.arange(len(d)), axis] < 0)
    rows = {k: [] for k in ('mesh', 'A', 'B', 'C', 'GP_VIS')}
    curves = {k: {name: t.zeros(2, STEPS, device=rays.device, dtype=t.float64)
                  for name in rows} for k in subsets}
    controls = []
    quadrature = []
    counts = t.zeros(2, 2, device=rays.device, dtype=t.float64)
    mismatches = t.zeros((), device=rays.device, dtype=t.int64)
    for batch, idx in enumerate(ids.split(args.batch)):
        r = rays[idx]
        y = reference(r, depth[idx])
        mismatches += (y[:, [HALF-1, STEPS-1]] != t.stack(
            (1.-r[:, 6], (1.-r[:, 6])*(1.-r[:, 7])), 1)).sum()
        # Cross-check both the training step (0.25h) and a 2x finer integral.
        trials = [local_samples(local, r, width) for width in WIDTHS]
        ab = trials[1]
        probs = t.stack([p[:, [(p.shape[1]-1)//2-1, -2]] for p in trials], 1)
        counts += (probs[:, 0]-probs[:, 1]).abs().sum(0)
        quadrature.append((probs-y[:, None, [HALF-1, STEPS-1], None]).square())
        gp, reconnect = gp_samples(model, r, VIS_SEED+batch, args.pairs)
        gp_vis = gp_prefix(f, r, VIS_SEED+batch, args.pairs)
        controls.append(t.stack([v for z in reconnect for v in
                                 (z.mean(1), score(z, y[:, STEPS-1]))], 1))
        for name, samples in zip(rows, (y, *ab.unbind(-1), gp, gp_vis)):
            row, pred, err = metrics(samples, y)
            rows[name].append(row)
            pair = t.stack((pred, err), 0)
            curves['all'][name] += pair.sum(1, dtype=t.float64)
            curves['outside'][name] += (pair*mask[idx][None, :, None]).sum(1, dtype=t.float64)
    if mismatches:
        raise ValueError('Sidecar does not match mesh half visibility')
    arrays = {k: t.cat(v).cpu().numpy().astype(np.float64) for k, v in rows.items()}
    arrays['gp_controls'] = t.cat(controls).cpu().numpy().astype(np.float64)
    arrays['quadrature'] = t.cat(quadrature).cpu().numpy().astype(np.float64)
    result = dict(test=str(test), seed=VIS_SEED, pairs=args.pairs, batch=args.batch,
                  length_h=(DT*np.arange(1, STEPS+1)).tolist(), limit=args.limit,
                  integration_mae_4h_8h_by_AB=(counts/len(ids)).cpu().tolist())
    for k, selected in subsets.items():
        stats = summarize(arrays, {name: v.cpu().numpy() for name, v in curves[k].items()},
                          selected.cpu().numpy(), nodes, sectors)
        result[k] = stats
        print(k, stats['count'], 'rays from', stats['nodes'], 'nodes')
        for name in (*rows, 'D'):
            print(name, ' '.join(f'{key}={stats[name][key]:.8f}' for key in ORDER[:4]+('hit_distance_w1_h',)))
        print('Paired', stats['paired'])
        print('Reconnected minus GP', {key: stats[key]['brier_minus_gp'] for key in CONTROLS})
    out = args.work/('visibility-smoke.json' if args.limit else 'visibility.json')
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=ROOT/'four-way-196')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--pairs', type=int, default=32)
    p.add_argument('--limit', type=int, default=0, help='Smoke test on a smaller number of rays')
    args = p.parse_args()
    if args.batch < 1 or args.pairs < 4 or args.pairs % 2 or args.limit < 0:
        p.error('Need a positive batch size, even pair count of at least four and nonnegative limit')
    run(args)
