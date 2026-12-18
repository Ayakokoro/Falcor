"""Audit VBM1 raster, same-surface BVH and reselected BVH masks.

Run with NumPy 2. Fractions are 0..1. Visibility and flips exclude invalid
lobes. Fallback includes invalid lobes and zero outgoing samples, weak
support includes all counts <= 1. The weights pool stored lobe amplitudes
(normalized per voxel) times positive view cosine over all payloads.
Fallback returns 1 in VisibilityMask.slang. The numbers are diagnostic
probe frequencies, not camera-hit counts, exposure changes or image errors.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

BASE = Path(__file__).resolve().parents[3] / 'captures/moana-mask-bvh'
SCENES = ('greasewood', 'cypress', 'moana', 'original')
VARIANTS = ('mask', 'paired', 'bvh')
PROBES = 512


def read(folder):
    data = (folder / 'cluster.bin.vbm').read_bytes()
    material = (folder / 'cluster.bin.vmat').read_bytes()
    ident, ver, header, rec, r, s, size, flags, geom_size, geom_hash = struct.unpack_from('<4s7I2Q', data)
    assert (ident, ver, header, flags) == (b'VBM1', 1, 48, 0)
    assert r in (4, 8) and s in (32, 128, 512) and rec == 4 + r*r*s//8
    assert len(data) == header + size*rec
    h = struct.unpack_from('<4s7I4Q', material)
    assert h[:6] == (b'VMT2', 2, 80, 12, size, 8)
    assert h[8:11] == (geom_size, geom_hash, len(data))
    mask_hash = 14695981039346656037
    for x in data:
        mask_hash = ((mask_hash ^ x)*1099511628211) & 0xffffffffffffffff
    assert mask_hash == h[11], f'VBM fingerprint mismatch in {folder}'
    # The only field that necessarily changes between variants is maskHash.
    mat_hash = hashlib.sha256(material[:56] + material[64:]).hexdigest()
    table = np.frombuffer(data, '<u4', offset=header).reshape(size, rec//4)
    meta = table[:, -1]
    directory = np.frombuffer(material, '<u4', count=3*size, offset=80).reshape(size, 3)
    params = np.frombuffer(material, '<f4', offset=80+size*12).reshape(-1, 11)
    assert np.all(meta & 255 == directory[:, 1])
    count = np.bitwise_count(meta & 255).astype(int)
    assert not np.any((meta >> 8) >> count)
    assert np.array_equal(directory[:, 0], np.cumsum(count) - count)
    assert np.sum(count) == len(params) and np.all(params[:, 0] > 0)
    assert np.allclose(np.linalg.norm(params[:, 1:4], axis=1), 1, atol=1e-5)
    rows = np.repeat(np.arange(size), count)
    slot = np.arange(len(rows)) - directory[rows, 0]
    active = ((meta[rows] >> (slot+8)) & 1).astype(bool)
    start, end = s*slot//count[rows], s*(slot+1)//count[rows]
    raw = table[:, :-1].reshape(size, s//32, r*r)
    groups = []
    for w in range(s//32):
        lo, hi = (np.clip(x-32*w, 0, 32) for x in (start, end))
        bits = ((1 << hi) - (1 << lo)).astype('<u4')
        valid = np.zeros(size, '<u4')
        np.bitwise_or.at(valid, rows[active], bits[active])
        assert not np.any(raw[:, w] & ~valid[:, None]), 'Samples outside an active lobe'
        groups.append(raw[rows, w] & bits[:, None])
    return dict(res=r, samples=s, metadata=meta, material=mat_hash, params=params[:, :4],
                active=active, budget=end-start, groups=groups)


def wrap(p):
    return (1-np.abs(p[:, ::-1]))*np.where(p >= 0, 1, -1)


def centers(r):
    idx = np.arange(r*r)
    xy = (np.c_[idx % r, idx // r] + .5)*2/r - 1
    z = 1 - np.abs(xy).sum(1)
    xyz = np.c_[np.where(z[:, None] < 0, wrap(xy), xy), z]
    return xyz/np.linalg.norm(xyz, axis=1, keepdims=True)


def lookup(v, r):
    """Outgoing bilinear weights including folded seams in VisibilityMask.slang."""
    xy = v[:, :2] / np.abs(v).sum(1, keepdims=True)
    pos = (np.where(v[:, 2:3] < 0, wrap(xy), xy)+1)*(r/2) - .5
    base = np.floor(pos).astype(int)
    t = pos-base
    out = np.zeros((len(v), r*r))
    for offset in ((0,0), (1,0), (0,1), (1,1)):
        x, y = (base + offset).T
        y = np.where((x < 0)|(x >= r), r-1-y, y)
        x = np.clip(x, 0, r-1)
        x = np.where((y < 0)|(y >= r), r-1-x, x)
        out[np.arange(len(v)), x+r*np.clip(y, 0, r-1)] += np.prod(1-np.abs(t-offset), axis=1)
    np.testing.assert_allclose(out.sum(1), 1)
    return out


def probes(record, counts):
    # Uniform-solid-angle Fibonacci directions. The effective number of
    # outgoing samples is the weighted count, including fractional taps.
    idx = np.arange(PROBES)
    z = 1-2*(idx+.5)/PROBES
    phi = np.pi*(3-np.sqrt(5))*idx
    xy = np.sqrt(1-z*z)
    dirs = np.c_[xy*np.cos(phi), xy*np.sin(phi), z]
    taps = lookup(dirs, record['res'])
    totals = np.zeros(4)
    for j in range(0, len(counts), 2048):
        block = slice(j, j+2048)
        p = record['params'][block]
        w = p[:, :1]*np.maximum(p[:, 1:] @ dirs.T, 0)
        n = counts[block] @ taps.T
        totals += [w.sum(), (w*(n <= 1e-12)).sum(), (w*(n <= 1+1e-12)).sum(), (w*n).sum()]
    return dict(lerp_directions=PROBES, lerp_fallback_weight=totals[1]/totals[0],
                lerp_weak_weight=totals[2]/totals[0], lerp_mean_support=totals[3]/totals[0])


def summary(rec, cos):
    valid = rec['active']
    budget = valid * rec['budget']
    front = cos > 1e-5
    w = rec['params'][:, :1] * np.where(front, cos, 0)
    counts = sum(np.bitwise_count(g).astype(np.int16) for g in rec['groups'])
    union = sum(int(np.bitwise_count(np.bitwise_or.reduce(g, axis=1)).sum()) for g in rec['groups'])
    f_union = sum(int(np.bitwise_count(np.bitwise_or.reduce(g, axis=1, where=front)).sum())
                  for g in rec['groups'])
    samples = int(budget.sum())
    support = int(counts[front].sum())
    return dict(nodes=len(rec['metadata']), lobes=len(valid), invalid_lobes=int((~valid).sum()),
                directions=cos.shape[1], samples_per_node=rec['samples'], valid_samples=samples,
                visible_bits=int(counts.sum()), bits=samples*cos.shape[1],
                visibility=float(counts.sum()/(samples*cos.shape[1])),
                front_visibility=float(support/(budget @ front.sum(1))),
                empty_samples=samples-union, empty_front_samples=samples-f_union,
                empty_front_rate=(samples-f_union)/samples, front_pairs=int(front.sum()),
                fallback_pairs=int(((counts == 0)&front).sum()),
                fallback_rate=float((counts[front] == 0).mean()),
                fallback_weight=float(w[counts == 0].sum()/w.sum()),
                invalid_weight=float(w[~valid].sum()/w.sum()),
                weak_weight=float(w[counts <= 1].sum()/w.sum()),
                **probes(rec, counts))


def analyze(folder):
    records = {key: read(folder/'variants'/key) for key in VARIANTS}
    a,b = records['mask'], records['paired']
    assert all(rec['material'] == a['material'] and rec['res'] == a['res']
               and rec['samples'] == a['samples'] for rec in records.values())
    np.testing.assert_array_equal(a['metadata'], b['metadata'])
    dirs = centers(a['res'])
    np.testing.assert_allclose(lookup(dirs, a['res']), np.eye(len(dirs)), atol=1e-12)
    cos = a['params'][:, 1:] @ dirs.T
    result = {key: summary(rec, cos) for key, rec in records.items()}
    # Both selection rules require a visible front view. Only paired is
    # allowed to keep selected points whose new front signature is empty.
    assert result['mask']['empty_front_samples'] == result['bvh']['empty_front_samples'] == 0
    # Only paired evaluates the exact same accepted points. Reselection
    # changes the bit-to-point map, so XOR with bvh would be misleading.
    lost = sum(np.bitwise_count(x & ~y).astype(np.int16) for x,y in zip(a['groups'], b['groups']))
    gained = sum(np.bitwise_count(y & ~x).astype(np.int16) for x,y in zip(a['groups'], b['groups']))
    bits, visible = result['mask']['bits'],result['mask']['visible_bits']
    down, up = int(lost.sum()), int(gained.sum())
    assert visible-down+up == result['paired']['visible_bits']
    result['flips'] = dict(bits=bits, lost=down, gained=up, lost_rate=down/bits, gained_rate=up/bits,
                           lost_of_visible=down/visible, unchanged_on=visible-down,
                           unchanged_off=bits-visible-up, front_lost=int(lost[cos>1e-5].sum()),
                           front_gained=int(gained[cos>1e-5].sum()))
    return result


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', nargs='*', default=SCENES)
    args = parser.parse_args()
    data = {}
    for scene in args.scenes:
        if scene not in SCENES:
            parser.error(f'Unknown scene {scene}')
        data[scene] = analyze(BASE/scene)
        print(scene, data[scene]['flips'], flush=True)
    out = BASE/'diagnostics'
    out.mkdir(exist_ok=True, parents=True)
    (out/'stats.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    write_csv(out/'stats.csv', [dict(scene=s, variant=k, **d[k]) for s,d in data.items() for k in VARIANTS])
    write_csv(out/'flips.csv', [dict(scene=s, **d['flips']) for s,d in data.items()])
