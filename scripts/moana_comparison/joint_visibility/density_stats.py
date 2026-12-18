"""Evaluate conditional visibility at the centers of the 16 mask directions.

These are offline per-lobe measurements. They do not estimate screen-space
errors or camera hit frequencies. Within each lobe, seven disjoint blocks of
the same pseudo-random sequence provide the 512-slot trials. A trial's 32
and 128 slots are prefixes. The last 4096 slots form a separate reference.
Seven blocks leave enough room even when equal lobe division rounds unevenly.

The reference uses the same accepted BVH points with either unit weights
("area") or per-point projected weights max(0, geometric_normal.view)
("projected"). Both references are finite estimates. A direction must have
support in both references. Missing test support instead returns 1, as in
VisibilityMask.slang. Ordered pairs of distinct front-facing directions are
weighted by stored lobe amplitude times both positive lobe cosines.
"""
import argparse
import json
from pathlib import Path

import mask_stats as mask
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / 'captures/moana-density'
SLOTS, REFERENCE, TRIALS = 8192, 4096, 7
BUDGETS = (0, 32, 128, 512)
DIRS = mask.centers(4)
BUCKETS = (('<100', 0, 100), ('100-999', 100, 1000), ('1000-9999', 1000, 10000),
           ('10000-99999', 10000, 100000), ('>=100000', 100000, np.inf), ('all', 0, np.inf))


def quota(total, k, count):
    return (k+1)*total//count - k*total//count


def conditional(bits, weights=None):
    """Return [..., view, light] and [..., view] for binary [..., point, direction]."""
    visible = bits if weights is None else bits*weights
    den = visible.sum(axis=-2)
    joint = visible.swapaxes(-1, -2) @ bits
    ratio = np.divide(joint, den[..., None], out=np.ones_like(joint), where=den[..., None] > 1e-12)
    return ratio.clip(0., 1.), den


def score(signatures, normals, params, k, count):
    """One compact lobe slot, batched over payloads sharing the same lobe count."""
    ref_size = quota(REFERENCE, k, count)
    block = quota(512, k, count)
    assert signatures.shape[1] == quota(SLOTS, k, count)
    assert TRIALS*block <= signatures.shape[1]-ref_size
    bits = (signatures[..., None] >> np.arange(16, dtype=np.uint16) & 1).astype(float)
    reference = bits[:, -ref_size:]
    geo = normals[:, -ref_size:]
    assert np.allclose(np.linalg.norm(geo, axis=-1), 1., atol=1e-4)
    area, d_area = conditional(reference)
    projected, d_proj = conditional(reference, np.maximum(0., geo @ DIRS.T))
    cos = params[:, 1:] @ DIRS.T
    cos[cos <= 1e-5] = 0.
    mass = params[:, :1, None]*cos[:, :, None]*cos[:, None, :]
    mass[:, np.arange(16), np.arange(16)] = 0.
    common = (d_area > 0) & (d_proj > 1e-12)
    weights = mass * common[:, :, None]
    weight = np.stack([m.sum((1, 2)) for m in (mass, weights)], 1)
    # Aggregate errors to each voxel before computing per-voxel comparisons.
    trials = bits[:, :TRIALS*block].reshape(len(bits), TRIALS, block, 16)
    sums = np.zeros((len(bits), len(BUDGETS), TRIALS, 7))
    for i, budget in enumerate(BUDGETS):
        if budget:
            pred, den = conditional(trials[:, :, :quota(budget, k, count)])
            outgoing = weights.sum(-1)[:, None, :]
            sums[:, i, :, 4] = (outgoing*(den == 0)).sum(-1)
            sums[:, i, :, 5] = (outgoing*(den <= 1)).sum(-1)
            sums[:, i, :, 6] = (outgoing*den).sum(-1)
        else:
            pred = 1.
        for j, target in enumerate((area, projected)):
            err = (pred-target[:, None])*weights[:, None]
            sums[:, i, :, j] = np.abs(err).sum((-2, -1))
            sums[:, i, :, 2+j] = err.sum((-2, -1))
    return sums, weight


def analyze(folder):
    polys = np.fromfile(folder/'polys.bin', '<u4')
    n = len(polys)
    counts = np.fromfile(folder/'count.bin', '<u4').reshape(n, 8)
    signatures = np.memmap(folder/'accepted.bin', mode='r', dtype='<u2').reshape(n, SLOTS)
    normals = np.memmap(folder/'normal.bin', mode='r', dtype='<f4').reshape(n, SLOTS, 3)
    mat = folder/'cluster.bin.vmat'
    assert np.fromfile(mat,'<u4',count=5)[4] == n
    directory = np.fromfile(mat,'<u4',offset=80,count=3*n).reshape(n,3)
    lobes = np.bitwise_count(directory[:,1]).astype(int)
    assert np.all(lobes <= 8) and np.array_equal(directory[:,0], np.cumsum(lobes)-lobes)
    params = np.fromfile(mat,'<f4',offset=80+12*n).reshape(lobes.sum(),11)[:, :4]
    assert np.all(params[:,0] > 0) and np.allclose(np.linalg.norm(params[:,1:],axis=1),1.,atol=1e-5)
    sums = np.zeros((n, len(BUDGETS), TRIALS, 7))
    weight = np.zeros((n, 2))
    short = np.zeros(n, dtype=int)
    for count in range(1,9):
        rows = np.flatnonzero(lobes == count)
        for k in range(count):
            start, end = SLOTS*k//count, SLOTS*(k+1)//count
            assert (counts[rows,k] <= end-start).all()
            complete = counts[rows,k] == end-start
            short[rows] += ~complete
            valid = rows[complete]
            for a in range(0,len(valid),32):
                ids = valid[a:a+32]
                sig = signatures[ids, start:end]
                assert np.all(sig != 0)
                partial, mass = score(sig, normals[ids, start:end], params[directory[ids,0]+k], k, count)
                sums[ids] += partial
                weight[ids] += mass
    return polys, lobes, short, weight, sums


def summarize(scene, arrays):
    polys, lobes, short, weight, sums = arrays
    rows, repeats = [], []
    for name, low, high in BUCKETS:
        keep = (polys >= low) & (polys < high)
        if not keep.any():
            continue
        valid = keep & (weight[:,1] > 0)
        all_mass, mass = weight[keep].sum(0)
        base = dict(scene=scene, polygons=name, nodes=int(keep.sum()), valid_nodes=int(valid.sum()),
                    lobes=int(lobes[keep].sum()), short_lobes=int(short[keep].sum()),
                    supported_weight=float(mass/all_mass) if all_mass else None)
        if not valid.any():
            rows.append(base)
            continue
        pooled = sums[valid].sum(0)/mass
        per_voxel = sums[valid,:,:,:2]/weight[valid,1,None,None,None]
        for j, ref in enumerate(('area', 'projected')):
            for i, budget in enumerate(BUDGETS):
                key = dict(**base, reference=ref, budget=budget or 'off')
                z = pooled[i]
                diff = (per_voxel[:,i,:,j]-per_voxel[:,0,:,j])
                worse = diff.mean(1) > 1e-7
                row = dict(**key, mae=z[:,j].mean(), mae_std=z[:,j].std(ddof=1),
                           first_mae=z[0,j], bias=z[:,2+j].mean(),
                           fallback=z[:,4].mean() if budget else None,
                           weak=z[:,5].mean() if budget else None,
                           outgoing=z[:,6].mean() if budget else None,
                           voxel_mean_mae=per_voxel[:,i,:,j].mean(),
                           voxel_p95_mae=np.quantile(per_voxel[:,i,:,j].mean(1), .95),
                           worse_voxels=int(worse.sum()), worse_fraction=worse.mean(),
                           first_worse_fraction=(diff[:,0]>1e-7).mean(),
                           worse_by_005_fraction=(diff.mean(1)>.05).mean())
                rows.append(row)
                for trial, observation in enumerate(z):
                    repeats.append(dict(**key, trial=trial, mae=observation[j], bias=observation[2+j],
                                        fallback=observation[4] if budget else None))
    return rows, repeats


def self_test():
    # Every lobe has enough independent samples, including rounding cases.
    for count in range(1,9):
        for n in (*BUDGETS, REFERENCE, SLOTS):
            assert sum(quota(n,k,count) for k in range(count)) == n
        for k in range(count):
            assert TRIALS*quota(512,k,count)+quota(REFERENCE,k,count) <= quota(SLOTS,k,count)
    bits = np.array([[[1.,1.],[1.,0.],[0.,0.]]])
    c, d = conditional(bits)
    np.testing.assert_array_equal(c, [[[1.,.5],[1.,1.]]])
    np.testing.assert_array_equal(d, [[2.,1.]])
    c, d = conditional(bits, np.array([[[3.,0.],[1.,0.],[1.,1.]]]))
    np.testing.assert_array_equal(c, [[[1.,.75],[1.,1.]]])
    np.testing.assert_array_equal(d, [[4.,0.]])
    # Constant visible geometry. Then perturb a single trial, leaving the
    # reference unchanged. The 32-slot estimate should change the most.
    sig = np.full((2, SLOTS//8),65535,'<u2')
    normal = np.broadcast_to(DIRS[0],sig.shape+(3,))
    params = np.tile(np.r_[1.,DIRS[0]],(2,1))
    sig[1,0] = 1
    sums, w = score(sig, normal, params, 0, 8)
    assert (w>0).all()
    np.testing.assert_allclose(sums[0,:,:,:4], 0., atol=1e-12)
    np.testing.assert_allclose(sums[1,:,1:,:4], 0., atol=1e-12)
    assert sums[1,1,0,0] > sums[1,2,0,0] > sums[1,3,0,0] > 0
    a = np.array([1,100000])
    rows,_ = summarize('test',(a,np.ones(2,int),np.zeros(2,int),w,sums))
    row = next(r for r in rows if r['polygons']=='all' and r['budget']==32)
    assert row['worse_fraction']==.5
    print('Density metric checks passed.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('scenes',nargs='*',default=['original','moana'])
    args=parser.parse_args()
    if args.self_test:
        self_test()
        raise SystemExit
    scenes = {s:analyze(ROOT/s/'bake') for s in args.scenes}
    if len(scenes)>1:
        scenes['combined']=tuple(np.concatenate(parts) for parts in zip(*scenes.values()))
    summary, repeats = [], []
    for scene, data in scenes.items():
        rows, trials = summarize(scene,data)
        summary.extend(rows)
        repeats.extend(trials)
        for r in rows:
            if r.get('reference')=='projected' and r['polygons'] in ('all','10000-99999','>=100000'):
                print(f"{scene:9} {r['polygons']:12} {r['budget']:>3} MAE {r['mae']:.5f} "
                      f"sd {r['mae_std']:.5f} worse {r['worse_fraction']:.2%} n={r['valid_nodes']}")
    out=ROOT/'diagnostics'
    out.mkdir(parents=True,exist_ok=True)
    # Put a complete row first for the CSV schema, even if a bucket had no support.
    summary.sort(key=lambda r:'reference' not in r)
    mask.write_csv(out/'density_stats.csv',summary)
    mask.write_csv(out/'density_repeats.csv',repeats)
    (out/'density_stats.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
