"""Exact geometry, visible material and mask integration."""
from pathlib import Path
import struct
import subprocess
import sys
import shutil
import uuid
import re
import csv
import math
from contextlib import contextmanager
from typing import NamedTuple


@contextmanager
def scratch_directory(work):
    # Use inherited workspace permissions (Python 3.13's Windows mkdtemp ACL
    # excludes restricted-token build workers).
    root = work / ('compatibility-' + uuid.uuid4().hex)
    root.mkdir()
    try:
        yield root
    finally:
        assert root.resolve().parent == work.resolve()
        shutil.rmtree(root)


def fingerprint(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return len(data), value


def geometry(path):
    data = bytearray(path.read_bytes())
    # GridData has four alignment bytes before its size_t; they are not data.
    data[36:40] = bytes(4)
    payloads = struct.unpack_from('<Q', data, 40)[0]
    depth = struct.unpack_from('<I', data, 56)[0]
    counts = struct.unpack_from(f'<{depth + 1}I', data, 60)
    nodes = sum(counts)
    node_start = 60 + 4 * len(counts)
    voxel_start = node_start + nodes * 12
    assert len(data) == voxel_start + payloads * 176, 'Unexpected v4 geometry stride'
    meta = dict(line.split('=', 1) for line in Path(str(path) + '.meta').read_text().splitlines() if '=' in line)
    assert meta['version'] == '4' and meta['projectionEncoding'] == 'octahedral'
    assert int(meta['totalNodes']) == nodes
    first_baked = sum(counts[:depth - int(meta['generatedLodLevels'])])
    assert payloads == nodes - first_baked
    for node in range(nodes):
        index = struct.unpack_from('<I', data, node_start + 12 * node + 8)[0]
        assert index == (node - first_baked if node >= first_baked else 0xffffffff)
    return bytes(data), payloads, depth, counts, node_start, voxel_start


class Material(NamedTuple):
    area: float
    lobes: dict[int, bytes]  # original source slot -> unmodified FP32 payload


def extension(path, expected_lods, with_masks=True):
    _, _, depth, counts, _, _ = geometry(path)
    records = sum(counts[depth - expected_lods:])
    source = path.read_bytes()
    material = Path(str(path) + '.vmat').read_bytes()
    h = struct.unpack_from('<8I4Q4I', material)
    assert h[:8] == (0x32544d56, 2, 80, 12, records, 8, depth, expected_lods)
    assert h[8:10] == fingerprint(source) and h[12:] == (0, 0, 0, 0)
    masks = Path(str(path) + '.vbm').read_bytes() if with_masks else None
    if with_masks:
        assert h[10:12] == fingerprint(masks), 'Material/mask pairing differs'
        mh = struct.unpack_from('<8I2Q', masks)
        res,samples=mh[4:6]
        assert res in (4,8) and samples in (32,128,512)
        stride=res*res*samples//8+4
        assert mh[:8] == (0x314d4256, 1, 48, stride, res, samples, records, 0)
        assert mh[8:] == fingerprint(source)
        assert len(masks) == 48 + stride * records
    else:
        assert h[10:12] == (0, 0)
    decoded = []
    next_lobe = 0
    pool = 80 + records * 12
    for index in range(records):
        first, source_lobes, area = struct.unpack_from('<IIf', material, 80 + index * 12)
        assert first == next_lobe and source_lobes <= 0xff, ('invalid packed range', index)
        assert math.isfinite(area) and area >= 0
        lobes = {}
        for k in range(8):
            if source_lobes & (1 << k):
                start = pool + next_lobe * 44
                raw = material[start:start + 44]
                fields = struct.unpack('<11f', raw)
                assert all(map(math.isfinite, fields)) and fields[0] > 0
                assert 0.99 <= sum(n*n for n in fields[1:4]) <= 1.01
                lobes[k] = raw
                next_lobe += 1
        decoded.append(Material(area, lobes))
        if with_masks:
            metadata = struct.unpack_from('<I', masks, 48 + (index+1)*stride - 4)[0]
            assert metadata & 255 == source_lobes
    assert len(material) == pool + next_lobe * 44, 'Trailing bytes after packed lobe pool'
    return decoded, masks[48:] if with_masks else None


def check_inspector(inspector, model, path, cache, root, lods):
    """Compare re-analysis with the actual serialized production bake at two LODs."""
    data, _, depth, _, node_start, _ = geometry(path)
    materials, masks = extension(path, lods)
    for lod in (0, 1):
        output = root / f'inspect-lod{lod}'
        base = [str(inspector), '--scene', str(model), '--bin', str(path),
                '--tmp-dir', str(cache), '--lod', str(lod), '--cell', '0', '0', '0',
                '--visibility-bitmask', '--sample-frequency', '8', '--samples-per-polygon', '16',
                '--spherical-resolution', '8', '--block-count', '4', '--block-size', '4',
                '--ndf-resolution', '8', '--threads', '1']
        run = subprocess.run(base + ['--mode', 'all', '--out', str(output)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        summary = dict(line.split('=', 1) for line in (output / 'summary.txt').read_text().splitlines() if '=' in line)
        assert summary['materialModel'] == 'visible8' and summary['internalVisibility'] == 'bitmask'
        node = 0
        for _ in range(depth - lod):
            child, mask, _ = struct.unpack_from('<3I', data, node_start + node * 12)
            assert mask & 1, 'Fixture must contain cell 0,0,0'
            node = child
        index = struct.unpack_from('<I', data, node_start + node * 12 + 8)[0]
        material = materials[index]
        for k in range(8):
            observed = []
            for name in ('weight', 'normal', 'roughness', 'diffuse', 'specular'):
                observed.extend(map(float, summary[f'visibleLobe[{k}].{name}'].split(',')))
            assert len(observed) == 11
            active = observed[0] > 0 and any(observed[1:4])
            assert active == (k in material.lobes), ('source slot differs from inspector', lod, k)
            if not active:
                continue
            fields = struct.unpack('<11f', material.lobes[k])
            assert all(math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-7) for a, b in zip(fields, observed)), (lod, k, fields, observed)
        assert math.isclose(float(summary['visibleArea']), material.area, rel_tol=2e-6)
        assert int(summary['visibleBaked']) == 1
        count = int(summary["mask.resolution"])**2 * int(summary["mask.samples"]) // 32
        assert len(masks) == len(materials) * 4 * (count+1)
        words = struct.unpack_from(f'<{count+1}I', masks, index * (count+1) * 4)
        assert [int(summary[f'mask[{d}]']) for d in range(count)] + [int(summary['mask.metadata'])] == list(words)

        def range_line(file):
            with file.open('rb') as stream:
                assert stream.readline() == b'P5\n'
                return stream.readline()

        for name, reference_suffix in [('splitting_error', 'gt'), ('ndf', 'gt'),
                                        ('spherical_primitive', 'exact'), ('spherical_polygons', 'exact')]:
            assert range_line(output / f'{name}_{reference_suffix}.pgm') == range_line(output / f'{name}_approx.pgm')
        with (output / 'splitting_error.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        assert all(math.isfinite(float(row[c])) and float(row[c]) >= 0 for row in rows for c in 'rgba')
        assert all(math.isclose(float(row['b']), abs(float(row['r']) - float(row['g'])), abs_tol=2e-6, rel_tol=2e-5) for row in rows)
        off_output = root / f'inspect-off-lod{lod}'
        run = subprocess.run(base + ['--mode', 'splitting', '--internal-visibility', 'off', '--out', str(off_output)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        with (off_output / 'splitting_error.csv').open() as stream:
            off_rows = list(csv.DictReader(stream))
        assert len(rows) == len(off_rows)
        ratio_output = root / f'inspect-projected-lod{lod}'
        run = subprocess.run(base + ['--mode', 'splitting', '--internal-visibility', 'projected-area',
                                    '--no-visibility-bitmask', '--out', str(ratio_output)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        with (ratio_output / 'splitting_error.csv').open() as stream:
            ratio_rows = list(csv.DictReader(stream))
        assert len(ratio_rows) == len(rows)
        assert all(r['r'] == q['r'] and 0 <= float(r['g']) <= float(q['g']) + 2e-6 for r,q in zip(ratio_rows,off_rows))
        for masked, off in zip(rows, off_rows):
            assert masked['r'] == off['r'], 'Changing approximation mode changed the reference samples'
            assert float(masked['g']) <= float(off['g']) + 2e-6, 'Bitmask increased the surface response'


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    inspector = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
    work.mkdir(parents=True, exist_ok=True)
    with scratch_directory(work) as temp:
        root = Path(temp)
        model = root / 'cube.obj'
        model.write_text('''v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
vn 0 0 -1
vn 0 0 1
vn 0 -1 0
vn 0 1 0
vn -1 0 0
vn 1 0 0
f 1//1 4//1 3//1 2//1
f 5//2 6//2 7//2 8//2
f 1//3 2//3 6//3 5//3
f 4//4 8//4 7//4 3//4
f 1//5 5//5 8//5 4//5
f 2//6 3//6 7//6 6//6
''', encoding='ascii')

        logs = {}

        def run(name, *options, succeeds=True):
            output = root / (name + '.bin')
            command = [str(executable), str(model), '-o', str(output), '-r', '4', '-s', '8',
                       '--tmp-dir', str(root / (name + '-cache')), *options]
            result = subprocess.run(command, capture_output=True, text=True)
            assert (result.returncode == 0) == succeeds, result.stdout + result.stderr
            logs[name] = result.stdout
            return output

        run('removed-approximate', '-l', '1', '--lod-mode', 'approximate', succeeds=False)
        for lods in (0, 1):
            options = ['--lod-levels', str(lods), '-t', '1']
            name = f'lod{lods}'
            no_mask = run(name + '-no-mask', *options, '--no-visibility-bitmask')
            mask = run(name, *options, '--keep-temp')
            assert geometry(no_mask)[0] == geometry(mask)[0]
            assert extension(no_mask, lods, False)[0] == extension(mask, lods)[0]
            assert not Path(str(no_mask) + '.vbm').exists()
            assert not Path(str(mask) + '.vpa').exists()
            ratio = run(name + '-both', *options, '--projected-area-visibility')
            assert geometry(ratio)[0] == geometry(mask)[0] and extension(ratio, lods) == extension(mask, lods)
            area = Path(str(ratio) + '.vpa').read_bytes()
            count = geometry(ratio)[1]
            assert len(area) == 32 + 64 * count
            assert struct.unpack_from('<4I', area) == (0x31415056, 1, 64, count)
            assert all(math.isfinite(x) and x >= 0 for (x,) in struct.iter_unpack('<f', area[32:]))
            solo = run(name + '-ratio', *options, '--projected-area-visibility', '--no-visibility-bitmask', '--in-memory')
            assert Path(str(solo) + '.vpa').read_bytes() == area and not Path(str(solo) + '.vbm').exists()
            if inspector and lods:
                check_inspector(inspector, model, mask, root / (name + '-cache'), root, lods)
                memory = run('memory-multilevel', *options, '--in-memory')
                assert geometry(memory)[0] == geometry(mask)[0]
                assert extension(memory, lods) == extension(mask, lods)

            timed_name = name + '-timed'
            timed = run(timed_name, *options, '--timings')
            assert geometry(timed)[0] == geometry(mask)[0]
            assert extension(timed, lods) == extension(mask, lods)
            assert '[Timing] Load scene wall=' in logs[name]
            assert 'summed worker elapsed=' not in logs[name]
            clip_workers = 'Clip exact LODs workers' if lods else 'Clip clip workers'
            assert clip_workers in logs[timed_name]
            if lods:
                for stage in ['Clip leaves + exact LODs', 'Merge LOD 1', 'Analyze LOD 1']:
                    assert f'[Timing] {stage} wall=' in logs[timed_name]

            # Check real work accounting per level, not timing thresholds that
            # depend on machine load. Cube leaves and coarse nodes are solid.
            _, _, _, counts, _, _ = geometry(timed)
            totals = re.findall(r'analyzed nodes=(\d+), polygons=(\d+), solid=(\d+), primitive samples=(\d+)', logs[timed_name])
            expected_counts = [counts[-1]] + ([counts[-2]] if lods else [])
            assert [int(row[0]) for row in totals] == expected_counts
            for nodes, polygons, solid, samples in totals:
                assert int(nodes) == int(solid) and int(polygons) >= int(nodes)
                assert int(samples) == int(solid) * 16 * 4 * 8
            for section in logs[timed_name].split('    task totals:')[1:]:
                task_values = re.findall(r'^      .+: ([\d.]+) s \(([\d.]+)%\)', section, re.MULTILINE)
                assert len(task_values) == 15  # 14 timed tasks + unaccounted time
                assert all(float(seconds) >= 0 for seconds, _ in task_values)
                assert abs(sum(float(percent) for _, percent in task_values) - 100) < 0.01

        outputs = []
        for name, options in [('disk1', ['-t', '1']), ('disk2', ['-t', '2']),
                              ('memory', ['--in-memory', '-t', '1'])]:
            path = run(name, '--visibility-bitmask', *options)
            outputs.append(extension(path, 0))
        assert outputs[0] == outputs[1] == outputs[2], 'Material/mask bake depends on scheduling or pipeline'

        for name, options in [('disk2', ['-t', '2']), ('memory', ['--in-memory', '-t', '1'])]:
            timed = run(name + '-timed', '--visibility-bitmask', '--timings', *options)
            untimed = root / (name + '.bin')
            assert geometry(timed)[0] == geometry(untimed)[0]
            assert extension(timed, 0) == outputs[0], 'Profiling changed threaded/in-memory results'
            assert 'worker 0: wall=' in logs[name + '-timed']
            assert ('worker 1: wall=' in logs[name + '-timed']) == (name == 'disk2')

        # Replacing a masked bake with a no-mask bake must retire the stale mask.
        material = run('memory', '--in-memory', '--no-visibility-bitmask', '-t', '1')
        extension(material, 0, False)
        assert not Path(str(material) + '.vbm').exists()
        Path(str(root / 'broken.bin') + '.vbm').mkdir()
        run('broken', '--visibility-bitmask', succeeds=False)
    print('Visibility pipeline: v4 geometry, exact LODs, paired masks, determinism, timing and output failure passed.')
    if inspector:
        print('Inspector pipeline: serialized material/mask parity at two LODs, visibility modes and common image scales passed.')


if __name__ == '__main__':
    main()
