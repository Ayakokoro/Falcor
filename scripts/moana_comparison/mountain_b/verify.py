"""Verify M1 MountainB leaf-only vegetation against the six original mixed grids."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


HERE = Path(__file__).resolve().parents[3] / 'build/moana-mountainb-bake'
MANIFEST = Path.home() / 'MoanaVoxelBakes/grids/isDunesBVegetation/scene-m1-dunes.json'
ORIGIN = np.array([-21728.0390625, -26817.021484375, -70600.4140625])
PITCH = 73.98064422607422
# Half-open boxes in the 1024^3 parent. Each is a complete Morton subtree.
BOXES = {
    'A': ((256, 320, 896), 64),
    'B': ((320, 320, 896), 64),
    'C': ((384, 352, 928), 32),
    'D': ((384, 352, 912), 16),
    'E': ((384, 368, 912), 16),
}
NAMES = ['coarse', *BOXES]
POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype='u1')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fnv(path):
    # Same byte order and padding as VisibleMaterialFile::fingerprint().
    value = 14695981039346656037
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            for b in chunk:
                value = ((value ^ b) * 1099511628211) & 0xffffffffffffffff
    return value


def chunks(n):
    for i in range(0, n, 131072):
        yield slice(i, min(i + 131072, n))


def morton(xyz):
    return sum(((c >> bit) & 1) << (3*bit + axis) for axis, c in enumerate(xyz) for bit in range(10))


def check_boxes(boxes=BOXES):
    spans = []
    for xyz, width in boxes.values():
        require(all(0 <= c <= 1024 - width and c % width == 0 for c in xyz), 'Unaligned child')
        first = morton(xyz)
        spans.append((first, first + width**3))
    spans.sort()
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), 'Overlapping fine boxes')


def leaf_keys(nodes, counts, num):
    n = len(nodes)
    require(np.all(nodes[:n-num, 2] == 0xffffffff), 'Unexpected ancestor payload')
    require(np.array_equal(nodes[n-num:, 2], np.arange(num, dtype='<u4')), 'Payload order')
    keys = np.array([0], dtype='<u4')
    base = 0
    for count in counts:
        end = base + count
        require(len(keys) == count, 'Level size mismatch')
        masks = nodes[base:end, 1]
        if end == n:
            require(not masks.any(), 'Leaf has children')
            break
        require(np.all((masks > 0) & (masks <= 255)), 'Invalid child mask')
        pop = POPCOUNT[masks]
        require(np.array_equal(end + np.cumsum(pop) - pop, nodes[base:end, 0]), 'Invalid child links')
        parents, octants = np.nonzero(masks[:, None] & (1 << np.arange(8, dtype='u1')))
        keys = (keys[parents] << 3) | octants.astype('<u4')
        base = end
    require(np.all(keys[1:] > keys[:-1]), 'Unordered or duplicate Morton keys')
    return keys


class Grid:
    def __init__(self, path, tag, levels, verify_fnv=False, *, boxes=BOXES):
        self.path = path
        lower, width = boxes.get(tag, ((0, 0, 0), 1024))
        ratio = 1 if tag == 'coarse' else 8
        expected_origin = ORIGIN + np.asarray(lower) * PITCH
        size = path.stat().st_size
        meta = dict(line.split('=', 1) for line in Path(str(path)+'.meta').read_text().splitlines() if line)
        with path.open('rb') as f:
            header = struct.unpack('<6f3I4xQ3I', f.read(60))
            self.origin, self.pitch = header[:3], header[3:6]
            side = width * ratio
            num, depth = header[9], header[-1]
            require(self.pitch == (PITCH / ratio,) * 3, 'Wrong pitch')
            require(np.allclose(self.origin, expected_origin, rtol=0., atol=.01), 'Wrong block origin')
            require(depth == side.bit_length()-1 and header[6:9] == (side,)*3, 'Wrong grid dimensions')
            counts = list(struct.unpack(f'<{depth+1}I', f.read(4*(depth+1))))
            n = sum(counts)
            require(counts[0] == 1 and min(counts) > 0 and sum(counts[-1-levels:]) == num, 'Bad node counts')
            require(size == f.tell() + n*12 + num*176, 'Geometry length mismatch')
            nodes = np.fromfile(f, dtype='<u4', count=n*3).reshape(-1, 3)
            offset = f.tell()
        require(meta['version'] == '4' and int(meta['maxDepth']) == depth, 'Wrong v4 metadata')
        require(meta['projectionEncoding'] == 'octahedral' and int(meta['projectionResolution']) == 4, 'Projection format')
        require(int(meta['totalNodes']) == n and int(meta['generatedLodLevels']) == levels
                and int(meta['binarySize']) == size, 'Metadata mismatch')
        self.keys = leaf_keys(nodes, counts, num)
        del nodes
        if tag == 'coarse':
            for child, (xyz, w) in boxes.items():
                start = morton(xyz)
                lo, hi = np.searchsorted(self.keys, [start, start + w**3])
                require(lo == hi, 'Coarse grid overlaps fine block ' + child)
        self.shift = num - len(self.keys)
        self.geom = np.memmap(path, mode='r', dtype='<f4', shape=(num,44), offset=offset)
        require(all(np.isfinite(self.geom[s]).all() for s in chunks(num)), 'Nonfinite geometry')
        vmat = Path(str(path) + '.vmat')
        with vmat.open('rb') as f:
            h = struct.unpack('<8I4Q4I', f.read(80))
        require(h[:9] == (0x32544d56, 2, 80, 12, num, 8, depth, levels, size) and not any(h[10:]), 'Wrong VMAT header')
        if verify_fnv:
            require(fnv(path) == h[9], 'Geometry fingerprint mismatch')
        self.rec = np.memmap(vmat, mode='r', dtype='<u4', shape=(num,3), offset=80)
        first, masks, area = self.rec.T
        area = area.view('<f4')
        require(np.all(masks <= 255) and np.isfinite(area).all() and np.all(area >= 0), 'Invalid VMAT record')
        self.sizes = POPCOUNT[masks]
        require(np.array_equal(first[1:], np.cumsum(self.sizes[:-1])) and first[0] == 0, 'VMAT directory order')
        total = int(first[-1]) + int(self.sizes[-1])
        require(total > 0 and vmat.stat().st_size == 80 + num*12 + total*44, 'VMAT pool size')
        self.lobes = np.memmap(vmat, mode='r', dtype='<f4', shape=(total,11), offset=80+num*12)
        gray = 0
        leaf_pool = int(first[self.shift])
        for s in chunks(total):
            data = self.lobes[s]
            require(np.isfinite(data).all() and np.all(data[:,0] > 0), 'Invalid active lobe')
            require(np.all((data[:,4] >= 0) & (data[:,4] <= 1)), 'Invalid lobe roughness')
            require(np.all(np.abs(np.sum(data[:,1:4]**2, axis=1) - 1) <= .01), 'Invalid normal')
            albedo = data[max(0, leaf_pool-s.start):, 5:8]
            gray += int(np.count_nonzero(np.all(np.abs(albedo-.5) <= 1e-4, axis=1)))
        self.report = dict(file=path.as_posix(), origin=self.origin, pitch=self.pitch[0], side=side,
                           additionalLOD=levels, nodes=n, payloads=num, occupiedLeaves=len(self.keys),
                           activeLobes=total, zeroLobeLeaves=int(np.count_nonzero(masks[self.shift:] == 0)),
                           grayLeafLobes=gray, geometryBytes=size, materialBytes=vmat.stat().st_size,
                           geometrySHA256=sha256(path), materialSHA256=sha256(vmat), vmatFNV64=f'{h[9]:016x}',
                           fnvChecked=verify_fnv, validBFSAndDirectory=True, finitePayloadsAndValidLobes=True)


def compare(old, new, tag, occupancy):
    require(new.origin == old.origin and new.pitch == old.pitch, 'Changed grid alignment')
    idx = np.searchsorted(old.keys, new.keys)
    require(idx[-1] < len(old.keys) and np.array_equal(old.keys[idx], new.keys), 'New cells outside old leaf set')
    idx += old.shift
    geom = np.empty(len(idx), dtype=bool)
    mat = np.empty_like(geom)
    for s in chunks(len(idx)):
        oi = idx[s]
        geom[s] = np.any(old.geom[oi].view('<u4') != new.geom[s].view('<u4'), axis=1)
        diff = np.any(old.rec[oi, 1:] != new.rec[s, 1:], axis=1)
        for j in range(8):
            take = np.flatnonzero((~diff) & (new.sizes[s] > j))
            before = old.rec[oi[take], 0] + j
            after = new.rec[s, 0][take] + j
            diff[take] = np.any(old.lobes[before].view('<u4') != new.lobes[after].view('<u4'), axis=1)
        mat[s] = diff
    changed = geom | mat
    # Re-clip the PBRT sources independently of the original grid and the
    # accelerated update using occupancy.cpp. Palm geometry also uses 0.5 gray.
    plant = np.fromfile(occupancy / f'{tag}.veg', dtype='<u4')
    land = np.fromfile(occupancy / f'{tag}.terrain', dtype='<u4')
    palms = np.fromfile(occupancy / f'{tag}.gray', dtype='<u4')
    extra = np.setdiff1d(new.keys, plant, assume_unique=True)
    missing = np.setdiff1d(plant, new.keys, assume_unique=True)
    old_delta = np.setxor1d(np.union1d(plant, land), old.keys, assume_unique=True)
    mixed = np.isin(new.keys,land,assume_unique=True)
    changed_outside = int(np.count_nonzero(changed & ~mixed))
    non_palm = 0
    for s in chunks(len(new.lobes)):
        gray = np.flatnonzero(np.all(np.abs(new.lobes[s,5:8]-.5) <= 1e-4, axis=1)) + s.start
        leaves = np.searchsorted(new.rec[:,0], gray, side='right')-1
        non_palm += int(np.count_nonzero(~np.isin(new.keys[leaves], palms)))
    print('Exact plant occupancy', tag, len(plant), 'extra', len(extra), 'missing', len(missing),
          'old union mismatch',len(old_delta),'non-palm gray', non_palm, 'changed outside', changed_outside,flush=True)
    return dict(removedLeaves=len(old.keys)-len(new.keys), retainedLeaves=len(new.keys),
                changedGeometry=int(geom.sum()), changedMaterial=int(mat.sum()), changedEither=int(changed.sum()),
                independentPlantLeaves=len(plant),terrainLeaves=len(land),mixedLeaves=int(mixed.sum()),
                oldUnionMismatch=len(old_delta), extra=len(extra), missing=len(missing), changedOutsideMixed=changed_outside,
                grayOutsidePalmGeometry=non_palm,
                bitIdenticalGeometryAndMaterial=int((~changed).sum()), sameWorldGrid=True, leafSubset=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', '--directory', type=Path, default=HERE, help='Folder containing coarse.bin and A.bin through E.bin')
    p.add_argument('--occupancy', type=Path, default=HERE, help='Directory populated by occupancy.exe')
    p.add_argument('--manifest', type=Path, default=MANIFEST)
    p.add_argument('--only', nargs='+', choices=NAMES, default=NAMES)
    p.add_argument('--output', type=Path)
    p.add_argument('--fnv', action='store_true', help='Recompute the VMT2 FNV hashes in Python (slow)')
    args = p.parse_args()
    require(len(args.only) == len(set(args.only)), 'Repeated block')
    names = set(args.only)
    output = args.output or args.dir / ('validation.json' if names == set(NAMES) else 'validation-'+'-'.join(args.only)+'.json')
    cfg = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    paths = [(args.manifest.parent / p['file']).resolve() for p in cfg['prototypes']]
    check_boxes()
    report = dict(source=args.manifest.as_posix(), scope='M1 MountainB, LOD 0. Compare to independent occupancy of vegetation and terrain. 842,540 palm triangles also use the gray fallback.',
                  finerBoxesDisjoint=True, coarseExcludesAllFineBoxes='coarse' in names, blocks={})
    for tag in args.only:
        stem = 'isMountainB' if tag == 'coarse' else 'mountainB-' + tag
        source, = [path for path in paths if path.stem == stem]
        print('Checking', tag, flush=True)
        old = Grid(source, tag, 3, args.fnv)
        new = Grid(args.dir / (tag+'.bin'), tag, 0, args.fnv)
        delta = compare(old, new, tag, args.occupancy)
        report['blocks'][tag] = dict(original=old.report, vegetation=new.report, leafComparison=delta)
        print(tag, delta, 'gray leaf lobes', new.report['grayLeafLobes'], flush=True)
        del old, new
    report['totals'] = {k: sum(item['leafComparison'][k] for item in report['blocks'].values())
                        for k in ('removedLeaves', 'retainedLeaves', 'mixedLeaves', 'changedEither', 'bitIdenticalGeometryAndMaterial')}
    report['totals']['vegetationBytes'] = sum(item['vegetation']['geometryBytes'] + item['vegetation']['materialBytes']
                                             for item in report['blocks'].values())
    report['totals']['grayLeafLobes'] = sum(item['vegetation']['grayLeafLobes'] for item in report['blocks'].values())
    print(report['totals'], flush=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for name, rec in report['blocks'].items():
        for key in ('oldUnionMismatch', 'extra', 'missing', 'changedOutsideMixed', 'grayOutsidePalmGeometry'):
            require(rec['leafComparison'][key]==0, f'{name}: {key}')


if __name__ == '__main__':
    main()
