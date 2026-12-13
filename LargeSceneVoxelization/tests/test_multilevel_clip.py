"""Check single-scan CPU clipping against independent leaf bakes."""
import base64
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

from test_visibility_pipeline import extension, geometry, scratch_directory


def instanced_scene(root):
    # With two workers, instances 0 and 2 occupy the first shard and fill the root cap.
    scene = root / 'instances.gltf'
    positions = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
    uri = 'data:application/octet-stream;base64,' + base64.b64encode(positions).decode('ascii')
    scene.write_text(json.dumps({
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1, 2]}],
        'nodes': [{'mesh': 0, 'translation': [0, 0, i * 0.2]} for i in range(3)],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
        'buffers': [{'uri': uri, 'byteLength': len(positions)}],
        'bufferViews': [{'buffer': 0, 'byteLength': len(positions)}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
                       'min': [0, 0, 0], 'max': [1, 1, 0]}],
    }), encoding='ascii')
    return scene


def bake(executable, scene, cache, options):
    cache.mkdir(exist_ok=True)
    return subprocess.run([str(executable), str(scene), '-o', str(cache / 'out.bin'),
                           '--tmp-dir', str(cache), '--keep-temp', '--clip-backend', 'cpu',
                           '--projection-backend', 'cpu', '--lod-mode', 'brute-force',
                           '-t', '2', '-s', '8', '--max-polygons-per-node', '2', *options],
                          capture_output=True, text=True, errors='replace')


def compare_levels(executable, scene, root):
    cache = root / 'multilevel'
    run = bake(executable, scene, cache, ['--min-resolution', '4', '-l', '3', '--visibility-bitmask'])
    assert run.returncode == 0, run.stdout + run.stderr
    scans = re.findall(r'CPU scene scans: (\d+), levels: (\d+), triangles processed: (\d+)', run.stdout)
    assert scans == [('1', '4', '3')], run.stdout
    data, _, depth, _, _, _ = geometry(cache / 'out.bin')
    assert depth == 3 and struct.unpack_from('<3I', data, 24) == (8, 8, 4)
    extension(cache / 'out.bin', depth)

    # Halving the minimum resolution preserves gridMin and doubles the spacing
    # for this rectangular fixture. Each single-level run is thus an independent
    # reference for the exact LOD's node keys, polygon bytes and capped order.
    for lod in range(depth):
        reference = root / f'reference-{lod}'
        run = bake(executable, scene, reference, ['--min-resolution', str(4 >> lod), '-l', '0'])
        assert run.returncode == 0, run.stdout + run.stderr
        level_dir = cache / (f'merge_lod_{lod}' if lod else 'merge')
        index = (level_dir / ('nodes.idx' if lod else 'leaves.idx')).read_bytes()
        reference_index = (reference / 'merge/leaves.idx').read_bytes()
        assert struct.unpack_from('<II', index, 16) == (depth, depth - lod)
        # Only the original grid depth differs in the two index headers.
        assert index[:16] == reference_index[:16] and index[20:] == reference_index[20:], lod
        assert (level_dir / 'polygons.dat').read_bytes() == (reference / 'merge/polygons.dat').read_bytes(), lod

    # The virtual root encloses the short axis in its lower half. The cap must
    # retain the first shard's triangles, in original winding and root coordinates.
    index = (cache / 'merge_lod_3/nodes.idx').read_bytes()
    assert len(index) == 48 and struct.unpack_from('<QQI', index, 24) == (0, 0, 2)
    faces = list(struct.iter_unpack('<5I12f', (cache / 'merge_lod_3/polygons.dat').read_bytes()))
    assert [p[:5] for p in faces] == [(0, 0, 0, 0, 3), (0, 0, 0, 2, 3)]
    origin = struct.unpack_from('<3f', data)
    width = struct.unpack_from('<f', data, 12)[0] * (1 << depth)
    for face in faces:
        assert face[5:8] == (0, 0, 1)
        z = 0.2 * face[3]
        for vertex, point in enumerate([(0, 0, z), (1, 0, z), (0, 1, z)]):
            for axis in range(3):
                expected = (point[axis] - origin[axis]) / width
                assert math.isclose(face[8 + 3 * vertex + axis], expected, abs_tol=1e-6)


def check_buffer_flush(executable, root):
    # Repeated faces fill several shard buffers. The last partial buffer must
    # reach merge even on a coarse level where the cap will discard its tail.
    scene = root / 'tail.obj'
    scene.write_text('v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 1 1 1\nv 0.9 1 1\nv 1 0.9 1\n'
                     + 'f 1 2 3\n' * 2048 + 'f 4 5 6\n', encoding='ascii')
    cache = root / 'tail'
    run = bake(executable, scene, cache, ['-r', '2', '-l', '1'])
    assert run.returncode == 0, run.stdout + run.stderr
    assert re.findall(r'\[Merge\] Level (\d+): collected (\d+) entries', run.stdout) == [('1', '2049'), ('0', '2049')]
    leaves = list(struct.iter_unpack('<5I12f', (cache / 'merge/polygons.dat').read_bytes()))
    assert [face[1] for face in leaves] == [0, 1, 2048]


def check_parent_without_leaves(executable, root):
    # The first face has area 1.5e-8 across the x=1 leaf boundary. Its parent
    # passes the 1e-8 area cutoff but neither half does. A second face gives
    # the octree an occupied leaf in a different parent.
    scene = root / 'sliver.obj'
    scene.write_text('v 0.99985 0.25 0.25\nv 1.00015 0.25 0.25\nv 1 0.2501 0.25\n'
                     'v 2.1 0.1 0.25\nv 2.7 0.1 0.25\nv 2.1 0.7 0.25\nf 1 2 3\nf 4 5 6\n', encoding='ascii')
    cache = root / 'sliver'
    run = bake(executable, scene, cache, ['--grid-layout', '0', '0', '0', '1', '4', '4', '4', '-l', '2'])
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'excluded 1 coarse nodes without occupied leaves' in run.stdout, run.stdout
    _, records, _, counts, _, _ = geometry(cache / 'out.bin')
    assert counts == (1, 1, 1) and records == 3
    extension(cache / 'out.bin', 2)


def check_spatial_tiles(executable, root):
    # The large transformed mesh uses triangle bins while a smaller mesh uses
    # an instance bin. Both cross tile boundaries at several LODs.
    scene = root / 'tile-crossings.pbrt'
    duplicate_indices = '0 1 2 ' * 1024
    scene.write_text('WorldBegin\nObjectBegin "crossing"\n'
                     'Shape "trianglemesh" "point3 P" '
                     '[ 1 1 1 14 3 5 2 14 11 4 2 14 ] "integer indices" [ '
                     + duplicate_indices + '2 1 3 ]\nObjectEnd\n'
                     'ObjectInstance "crossing"\nAttributeBegin\n'
                     'Translate 1 0 0\nObjectInstance "crossing"\nAttributeEnd\n'
                     'Shape "trianglemesh" "point3 P" [ 2 6 6 3 10 7 7 5 13 ] '
                     '"integer indices" [ 0 1 2 ]\n'
                     'Shape "trianglemesh" "point3 P" [ 10.1 10.1 10.1 10.9 10.1 10.1 10.1 10.8 10.2 ]\n',
                     encoding='ascii')
    regular = root / 'tile-reference'
    tiled = root / 'tile-exact'
    checkpoints = root / 'checkpoints'
    tile_flags = ['--clip-tile-size', '8', '--tile-checkpoints', str(checkpoints), '--clean']
    options = ['--grid-layout', '0', '0', '0', '1', '16', '16', '16', '-l', '3', '--visibility-bitmask']
    for cache, extra in ((regular, []), (tiled, tile_flags + ['--tile-workers', '2'])):
        run = bake(executable, scene, cache, options + extra)
        assert run.returncode == 0, run.stdout + run.stderr
        if extra:
            assert '[Tiles] bake 2/' in run.stdout
            assert not list(cache.glob('tiles_*'))
    for name in ('out.bin', 'out.bin.vmat', 'out.bin.vbm'):
        assert (tiled / name).read_bytes() == (regular / name).read_bytes(), name

    files = sorted(checkpoints.glob('*/*.tile'))
    assert len(files) > 2
    files[0].unlink()
    files[1].write_bytes(files[1].read_bytes()[:-1])
    resumed = root / 'tile-resumed'
    run = bake(executable, scene, resumed, options + tile_flags)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count('[Tiles] restored ') == len(files) - 2
    for name in ('out.bin', 'out.bin.vmat', 'out.bin.vbm', 'out.bin.meta'):
        assert (resumed / name).read_bytes() == (regular / name).read_bytes(), name
    changed = bake(executable, scene, root / 'tile-changed', options + tile_flags + ['-s', '16'])
    assert changed.returncode == 0 and '[Tiles] restored ' not in changed.stdout


def check_write_failure(executable, scene, root):
    cache = root / 'retry'
    blocked = cache / 'clip_lod_1/thread_0001.bin'
    blocked.mkdir(parents=True)
    options = ['--min-resolution', '2', '-l', '1']
    run = bake(executable, scene, cache, options)
    assert run.returncode != 0 and blocked.is_dir()
    assert not (cache / 'out.bin').exists()
    assert not any(p.is_file() for p in cache.glob('clip*/thread_*.bin'))
    blocked.rmdir()
    run = bake(executable, scene, cache, options)
    assert run.returncode == 0, run.stdout + run.stderr


def check_pending_lod_cleanup(executable, scene, root):
    cache = root / 'merge-failure'
    blocked = cache / 'merge_lod_1/polygons.dat'
    blocked.mkdir(parents=True)
    (blocked / 'marker').write_text('keep', encoding='ascii')
    run = bake(executable, scene, cache, ['--min-resolution', '2', '-l', '2'])
    assert run.returncode != 0 and 'Merge LOD' in run.stdout + run.stderr
    assert (blocked / 'marker').read_text(encoding='ascii') == 'keep'
    assert not any(cache.glob('clip*')) and not (cache / 'out.bin').exists()


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    with scratch_directory(work) as root:
        scene = instanced_scene(root)
        compare_levels(executable, scene, root)
        check_buffer_flush(executable, root)
        check_parent_without_leaves(executable, root)
        check_spatial_tiles(executable, root)
        check_write_failure(executable, scene, root)
        check_pending_lod_cleanup(executable, scene, root)


if __name__ == '__main__':
    main()
