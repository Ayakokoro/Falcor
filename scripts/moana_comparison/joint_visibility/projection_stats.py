"""Probe support of three 16-direction, 32-sample masks using NumPy 2.

The on-disk variant names are slots in the existing test plugin. Different
samplers assign different points to a bit, so comparing their XOR would be
misleading. Use mask_stats' reader, folded octahedral taps and 512 directions.

Ratios are in [0, 1]. "front" uses the 16 stored directions. "lerp" uses
interpolated outgoing counts as in VisibilityMask.slang, weighted across
payloads by lobe amplitude times positive view cosine. Invalid lobes and valid
lobes with a zero denominator both trigger the fully visible fallback. Weak
support (<= 1) includes fallback. Angles refer to the fitted lobe normal
stored in VMT2. These probes do not measure camera hit rates or image errors.
"""
import json
from pathlib import Path

import mask_stats as mask
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / 'captures/moana-mask-projection'
SLOTS = {'area': 'mask', 'projection': 'paired', 'mixed': 'bvh'}


def center_stats(rec, counts, cosine):
    front = cosine > 1e-5
    valid = rec['active']
    samples = int(rec['budget'][valid].sum())
    seen = np.bitwise_or.reduce(rec['groups'][0], axis=1, where=front)
    covered = (counts > 0) & front
    weight = rec['params'][:, :1] * np.where(front, cosine, 0)
    return dict(nodes=len(rec['metadata']), lobes=len(valid), invalid_lobes=int((~valid).sum()),
                valid_samples=samples, empty_front_samples=samples-int(np.bitwise_count(seen).sum()),
                front_pairs=int(front.sum()), front_support_rate=float(covered.sum()/front.sum()),
                front_support_weight=float(weight[covered].sum()/weight.sum()))


def probe_stats(records, counts):
    idx = np.arange(mask.PROBES)
    z = 1 - 2*(idx + .5)/mask.PROBES
    phi = np.pi*(3-np.sqrt(5))*idx
    xy = np.sqrt(1-z*z)
    dirs = np.c_[xy*np.cos(phi), xy*np.sin(phi), z]
    taps = mask.lookup(dirs, 4)
    params = records['area']['params']
    bands = ('0-45', '45-90')
    totals = {key: np.zeros((len(bands), 5)) for key in records}
    for start in range(0, len(params), 1024):
        block = slice(start, start+1024)
        p = params[block]
        cos = p[:, 1:] @ dirs.T
        weight = p[:, :1] * np.maximum(cos, 0)
        frontal = np.where(cos >= np.sqrt(.5), weight, 0)
        weights = (frontal, weight-frontal)
        for key, record in records.items():
            active = record['active'][block]
            n = counts[key][block] @ taps.T
            zero = (n <= 1e-12) & active[:, None]
            weak = n <= 1 + 1e-12
            for i, w in enumerate(weights):
                totals[key][i] += [w.sum(), w[~active].sum(), (w*zero).sum(),
                                   (w*weak).sum(), (w*n).sum()]

    def normalize(values):
        mass, invalid, zero, weak, samples = values
        fallback = (invalid + zero) / mass
        return dict(lerp_directions=mask.PROBES, lerp_support_weight=1-fallback,
                    lerp_fallback_weight=fallback, lerp_invalid_weight=invalid/mass,
                    lerp_valid_zero_weight=zero/mass, lerp_weak_weight=weak/mass,
                    lerp_mean_support=samples/mass)

    overall, angles = {}, []
    for key, per_band in totals.items():
        overall[key] = normalize(per_band.sum(axis=0))
        for band, row in zip(bands, per_band):
            angles.append(dict(variant=key, view_degrees=band, **normalize(row)))
    return overall, angles


def conditional_stats(records, counts, cosine, dirs):
    """Compare identical lobe/view/light tuples, excluding every fallback.

    Use the 16 stored direction centers, with weight = lobe amplitude
    times both positive cosines. This is diagnostic, not camera integration.
    """
    params = records["area"]["params"]
    positive = np.maximum(cosine, 0.)
    supported = np.logical_and.reduce([c > 0 for c in counts.values()])
    bands = ("same", "0-60", "60-120", "120-180")
    total = {b: np.zeros(2 + len(records)) for b in bands}
    for v in range(16):
        for l in range(16):
            dot = dirs[v] @ dirs[l]
            if dot < -1 + 1e-8:
                continue
            b = "same" if v == l else "0-60" if dot > .5 else "60-120" if dot > -.5 else "120-180"
            w = params[:, 0] * positive[:, v] * positive[:, l]
            total[b][0] += w.sum()
            w *= supported[:, v]
            total[b][1] += w.sum()
            for i, (key, rec) in enumerate(records.items()):
                group = rec["groups"][0]
                joint = np.bitwise_count(group[:, v] & group[:, l])
                total[b][2+i] += (w * joint / np.maximum(1, counts[key][:, v])).sum()
    rows = []
    for band, (all_mass, common, *values) in total.items():
        if not common:
            continue
        visibility = dict(zip(records, np.array(values)/common))
        if band == "same":
            np.testing.assert_allclose(list(visibility.values()), 1., rtol=1e-10)
        rows.append(dict(pair_degrees=band, common_weight=common/all_mass, **visibility))
    return rows


def analyze(folder):
    records = {key: mask.read(folder/'variants'/slot) for key, slot in SLOTS.items()}
    ref = records['area']
    assert all(rec['material'] == ref['material'] and (rec['res'], rec['samples']) == (4, 32)
               for rec in records.values())
    centers = mask.centers(4)
    np.testing.assert_allclose(mask.lookup(centers, 4), np.eye(16), atol=1e-12)
    cosine = ref['params'][:, 1:] @ centers.T
    counts = {key: np.bitwise_count(rec['groups'][0]) for key, rec in records.items()}
    overall, angles = probe_stats(records, counts)
    for key, rec in records.items():
        overall[key].update(center_stats(rec, counts[key], cosine))
    return overall, angles, conditional_stats(records, counts, cosine, centers)


if __name__ == '__main__':
    stats, angles, common = {}, [], []
    for scene in mask.SCENES:
        stats[scene], rows, pairs = analyze(ROOT/scene)
        angles.extend(dict(scene=scene, **row) for row in rows)
        common.extend(dict(scene=scene, **row) for row in pairs)
        for key, s in stats[scene].items():
            print(f"{scene:11} {key:10} front {s['front_support_rate']:7.2%} "
                  f"mean {s['lerp_mean_support']:.3f} weak {s['lerp_weak_weight']:7.2%} "
                  f"fallback {s['lerp_fallback_weight']:7.3%} "
                  f"(invalid {s['lerp_invalid_weight']:.3%} + zero {s['lerp_valid_zero_weight']:.3%})",
                  flush=True)
    out = ROOT/'diagnostics'
    out.mkdir(exist_ok=True, parents=True)
    mask.write_csv(out/'stats.csv', [dict(scene=s, variant=k, **d) for s, variants in stats.items()
                                     for k, d in variants.items()])
    mask.write_csv(out/'angles.csv', angles)
    mask.write_csv(out/'conditional.csv', common)
    (out/'stats.json').write_text(json.dumps(stats, indent=2, allow_nan=False)+'\n', encoding='utf-8')
