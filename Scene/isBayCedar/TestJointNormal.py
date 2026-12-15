"""Paired tests on independent mesh chords for the Bay Cedar visibility and normal fits.

Example: python -B Scene/isBayCedar/TestJointNormal.py control light joint
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch as t

from FitJointNormal import JointCanopy, generator, normal_data, probes_for_test
from FitVisibility import DEFAULT, load_chords, score


PAIRS = 8
VIS_BATCH = 4096
NORMAL_BATCH = 1024
VIS_SEED = 247144
NORMAL_SEED = 642922


def visibility(field, rays, ids):
    chunks = []
    rng = generator(VIS_SEED)
    for batch, idx in enumerate(ids.split(VIS_BATCH)):
        rng.manual_seed(VIS_SEED + batch)
        samples, target = field.sample(rays[idx], PAIRS, rng)
        err = score(samples, target)
        weighted = .25 * (err[:, 0] + err[:, 1]) + .5 * err[:, 2]
        chunks.append(t.stack((weighted, err[:, 2], samples[:, :, 2].mean(1), target[:, 2]), 1))
    values = t.cat(chunks).cpu().numpy().astype(np.float64)
    return dict(zip(('weighted_score', 'full_brier', 'transmission', 'mesh_transmission'), values.T))


def angular(field, rays, n, ids):
    probes = probes_for_test()
    chunks = []
    rng = generator(NORMAL_SEED)
    inside = t.zeros((), dtype=t.float64, device=rays.device)
    for batch, idx in enumerate(ids.split(NORMAL_BATCH)):
        rng.manual_seed(NORMAL_SEED + batch)
        sample, mass, start = field.response(rays[idx],probes,PAIRS,rng,paired=True,return_mass=True)
        target = (n[idx] @ probes.T).relu()
        err = score(sample, target)
        # Remove the DC response over the 32 probes per chord and noise pair.
        # The centered response still includes the probability of a hit.
        s, y = sample[:, :, :-1], target[:, :-1]
        centered = score(s - s.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True))
        # Conditional diagnostic on a fixed set of mesh hits. Divide after
        # pooling the draws. Count near-zero predicted probabilities explicitly.
        # A completely missing estimate gives zero response. This plug-in
        # statistic includes finite sampling noise unlike the paired score.
        conditional = s.mean(1)/mass.mean(1,keepdim=True).clamp_min(1.e-8)
        chunks.append(t.stack((err[:, :-1].mean(-1), centered.mean(-1), err[:, -1],
                               sample[:, :, -1].mean(1), target[:, -1],
                               (conditional-y).square().mean(-1), (mass.mean(1)<.02).float()), 1))
        inside += (1. - start) * len(idx)
    values = t.cat(chunks).cpu().numpy().astype(np.float64)
    names = ('lambert_mse', 'centered_mse', 'sun_mse', 'sun', 'mesh_sun',
             'conditional_mse','low_mass_fraction')
    return dict(zip(names, values.T)), float(inside / len(ids))


def paired_delta(a, b, nodes):
    """Ray-weighted mean difference, with a cluster-robust SE by source node."""
    d = a - b
    mean = d.mean()
    sums = np.bincount(nodes, weights=d - mean)
    groups = np.count_nonzero(np.bincount(nodes))
    if groups < 2:
        raise ValueError('At least two independent test nodes are required')
    se = np.sqrt(groups / (groups - 1) * np.sum(sums**2)) / len(d)
    return dict(delta=float(mean), se=float(se))


@t.no_grad()
def run(args):
    t.set_num_threads(4)
    if args.directional:
        from DirectionalCanopy import DirectionalCanopy
        field = DirectionalCanopy(args.base/'base',args.max_ell,args.kernel_pair)
    else:
        field = JointCanopy(args.base/'base')
    data = args.data or args.work
    paths = {'original': args.base / 'full/fitted'}
    for name in args.names:
        roots = [args.work,*(args.reference or [data])]
        root = next((base/name for base in roots if (base/name/'fit.json').is_file()),None)
        if root is None:
            raise FileNotFoundError(f'No fit.json for {name} under {roots}')
        config = json.loads((root/'fit.json').read_text())['config']
        if config.get('mixture') and not (root/'fitted/mixture.json').is_file():
            raise ValueError(f'Missing mixture metadata for {name}')
        if (config.get('kernel_pair') or config.get('mixture')) and not (root/'fitted/precision2.f32').is_file():
            raise ValueError(f'Missing fitted second tensor for {name}')
        if config.get('max_ell',.55) > args.max_ell:
            raise ValueError(f'Increase --max-ell for {name}')
        paths[name] = root/'fitted'
    if not args.directional and any((p/'precision.f32').exists() for p in paths.values()):
        raise ValueError('A directional model requires --directional')
    mixtures = {name:json.loads((p/'mixture.json').read_text()) for name,p in paths.items()
                if (p/'mixture.json').is_file()}
    # Reuse identical learned mean, amplitude and tensors. Only the way
    # the two components enter a realization changes in this control.
    if args.sum_of:
        key = args.sum_of
        if (not args.kernel_pair or key not in mixtures or mixtures[key]['mode']!='shared'
                or mixtures[key]['probability_first']!=.5 or key+'_sum' in paths):
            raise ValueError('--sum-of requires an equal-weight shared mixture and --kernel-pair')
        paths[key+'_sum'] = paths[key]
    if not args.kernel_pair and any((p/'precision2.f32').exists() for k,p in paths.items() if k not in mixtures):
        raise ValueError('Select --kernel-pair for all models in a paired-kernel comparison')
    field.write(field.params(field.warm_start(paths['original'])))
    rays, left, right = load_chords(data / 'test.f32', field, VIS_BATCH)
    # Both partitions of this independently generated file are test rays.
    ids = t.cat((left, right)).sort().values
    n, outside = normal_data(field, data / 'test-normals.f32', rays, ids, VIS_BATCH)
    per_node = len(rays) // field.count
    vis_node = ids.cpu().numpy() // per_node
    normal_node = outside.cpu().numpy() // per_node
    hit = (rays[outside,6:8].sum(1)>0).cpu().numpy()
    cond_keys = ('conditional_mse','low_mass_fraction')
    result = dict(canopy=type(field).__name__, max_ell=args.max_ell, kernel_pair=args.kernel_pair, mesh_hits=int(hit.sum()),
                  pairs=PAIRS, probes=32, chords=len(rays),
                  chords_per_node=per_node, valid=len(ids), outside=len(outside),
                  valid_nodes=len(np.unique(vis_node)), outside_nodes=len(np.unique(normal_node)),
                  visibility_seed=VIS_SEED, normal_seed=NORMAL_SEED, stats={}, paired={})
    print(f'Test chords {len(ids)} valid, {len(outside)} outside starts', flush=True)
    raw = {}
    result['mixtures'] = mixtures
    mixture = None
    for name, path in paths.items():
        model = field
        if name in mixtures:
            from MixtureCanopy import MixtureCanopy
            if mixture is None:
                mixture = MixtureCanopy(args.base/'base',args.max_ell)
            mixture.mode = mixtures[name]['mode']
            model = mixture
        model.write(model.params(model.warm_start(path)))
        vis = visibility(model, rays, ids)
        ang, start_inside = angular(model, rays, n, outside)
        for k in cond_keys:
            ang[k] = ang[k][hit]
        raw[name] = {**vis, **ang}
        stats = {k: float(v.mean()) for k, v in raw[name].items()}
        stats['start_inside'] = start_inside
        result['stats'][name] = stats
        print(name, ' '.join(f'{key}={val:.8f}' for key, val in stats.items()), flush=True)

    for baseline in dict.fromkeys(('original','control','tensor_t','tensor','narrow_n','wide_joint',
                                   'wide_n','wide_cond','pair_cond','pair_joint',*mixtures)):
        if baseline not in raw:
            continue
        deltas = result['paired'][baseline] = {}
        for name, values in raw.items():
            if name == baseline:
                continue
            deltas[name] = {
                key: paired_delta(val, raw[baseline][key], vis_node if key in vis else
                                  normal_node[hit] if key in cond_keys else normal_node)
                for key, val in values.items() if not key.startswith('mesh_')
            }
            print(f'{name} - {baseline}', ' '.join(
                f"{k}={v['delta']:+.8f} (SE {v['se']:.8f})" for k, v in deltas[name].items()
            ), flush=True)
    (args.work / 'test.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=DEFAULT.parent / 'visibility-fit-196')
    p.add_argument('--work', type=Path, default=DEFAULT.parent / 'joint-normal-196')
    p.add_argument('--data',type=Path,help='Directory with test chords, normals and earlier controls')
    p.add_argument('--reference',type=Path,action='append',help='Search directory for reference fields, repeatable')
    p.add_argument('--sum-of',help='Also test the additive kernel with the same shared mixture parameters')
    p.add_argument('--kernel-pair',action='store_true',help='Use common two-kernel draws, duplicating Q for single-kernel controls')
    p.add_argument('--max-ell',type=float,default=.55,help='Common maximum principal length in voxels')
    p.add_argument('--directional', action='store_true', help='Evaluate every model using DirectionalCanopy')
    p.add_argument('names', nargs='+', help='Fitted candidates, including control for paired control deltas')
    args = p.parse_args()
    args.directional = args.directional or args.kernel_pair
    if 'original' in args.names or len(set(args.names)) != len(args.names):
        p.error('List unique candidates only. The original field is always included.')
    run(args)
