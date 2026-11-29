"""Compare Slang triangle clipping with the production CPU clipper. Requires a GPU."""
import base64
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

from test_visibility_pipeline import comparable_memory_legacy, extension, legacy, scratch_directory


def compare_level(cpu, gpu, lod, depth):
    directory = 'merge' if lod == 0 else f'merge_lod_{lod}'
    filename = 'leaves.idx' if lod == 0 else 'nodes.idx'
    index = (cpu / directory / filename).read_bytes()
    assert index == (gpu / directory / filename).read_bytes(), ('node keys, offsets or counts', directory)
    magic, version, nodes, max_depth, level = struct.unpack_from('<IIQII', index)
    assert (magic, version, max_depth, level) == (0x49444C56, 2, depth, depth - lod)
    assert len(index) == 24 * (1 + nodes) and nodes > 0

    reference = (cpu / directory / 'polygons.dat').read_bytes()
    actual = (gpu / directory / 'polygons.dat').read_bytes()
    offset = polygons = 0
    for key, start, count, _ in struct.iter_unpack('<QQII', index[24:]):
        assert key >> 57 == depth - lod and start == offset and count > 0
        for _ in range(count):
            mesh, triangle, material, instance, vertices = struct.unpack_from('<5I', reference, offset)
            assert 3 <= vertices <= 6
            end = offset + 32 + 12 * vertices
            # Covers triangle identity/order, normal, winding and every clipped vertex.
            assert reference[offset:end] == actual[offset:end], (
                directory, key, mesh, triangle, material, instance, vertices)
            offset = end
        polygons += count
    assert offset == len(reference) == len(actual)
    return polygons


def bake_pair(executable, root, scene, options, exact_lods=0, memory=False, masks=False, threads=1):
    logs = {}
    for backend in ('cpu', 'slang'):
        command = [str(executable), str(scene), '--clip-backend', backend, '--projection-backend', 'cpu',
                   '-t', str(threads), '-s', '8', '-o', str(root / (backend + '.bin')),
                   '--tmp-dir', str(root / backend), '--keep-temp', *options]
        if memory:
            command.append('--in-memory')
        if masks:
            command.append('--visibility-bitmask')
        run = subprocess.run(command, cwd=root, capture_output=True, text=True, errors='replace')
        logs[backend] = run.stdout + run.stderr
        assert run.returncode == 0, logs[backend]

    records = re.findall(r'\[Slang clip\] level (\d+): (\d+) triangles, (\d+) candidates, '
                         r'(\d+) polygons, (\d+) batches', logs['slang'])
    stats = {int(level): tuple(map(int, values)) for level, *values in records}
    cpu, gpu = (root / (name + '.bin') for name in ('cpu', 'slang'))
    depth = legacy(cpu)[2]
    levels = list(range(depth + 1)) if memory else list(range(depth, depth - exact_lods - 1, -1))
    assert [int(record[0]) for record in records] == levels, logs['slang']
    for level in levels:
        triangles, candidates, polygons, batches = stats[level]
        assert triangles and candidates >= polygons > 0 and batches > 0, stats
        if not memory:
            kept = compare_level(root / 'cpu', root / 'slang', depth - level, depth)
            if '--max-polygons-per-node' in options:
                assert 0 < kept < polygons
            else:
                assert kept == polygons

    # Both bakes feed the same CPU analysis and projection stages.
    cpu_data = comparable_memory_legacy(cpu) if memory else legacy(cpu)[0]
    gpu_data = comparable_memory_legacy(gpu) if memory else legacy(gpu)[0]
    assert cpu_data == gpu_data, 'Grid, topology or voxel payload changed'
    if masks:
        assert extension(cpu, exact_lods) == extension(gpu, exact_lods), 'Visible material or mask changed'
    return stats


def boundary_scene(root):
    scene = root / 'boundaries.obj'
    (root / 'boundaries.mtl').write_text('newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n', encoding='ascii')
    # A face on the central split, an oblique triangle, and a collinear face.
    # Distinct OBJ materials also exercise mesh, material and instance IDs.
    scene.write_text('mtllib boundaries.mtl\n'
                     'v -2 -1 0\nv 2 -1 0\nv 0 1 0\n'
                     'v -2 0 -0.5\nv 2 0.875 0.5\nv -1 -0.75 0.125\n'
                     'v -2 0 0\nv 2 0 0\nv 0 0 0\n'
                     'usemtl red\nf 1 2 3\nusemtl blue\nf 4 5 6\nf 7 8 9\n', encoding='ascii')
    return scene


def instanced_scene(root):
    # Three transformed instances touch the same voxel. With two workers,
    # the first shard contains instances 0 and 2, and fills a cap of two.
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


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    with scratch_directory(work) as root:
        scene = boundary_scene(root)
        bake_pair(executable, root, scene, ['--min-resolution', '4', '-l', '2', '--lod-mode', 'brute-force'],
                  exact_lods=2, masks=True)
        bake_pair(executable, root, scene, ['--min-resolution', '4', '-l', '1'], memory=True, masks=True)
        bake_pair(executable, root, instanced_scene(root), ['-r', '1', '-l', '0', '--max-polygons-per-node', '2'],
                  threads=2)

        # The third triangle passes the area test in its parent but both
        # clipped halves fail at leaf depth. In-memory BFS retains that parent.
        scene = root / 'threshold.obj'
        scene.write_text('v -1 -1 1\nv -0.9 -1 1\nv -1 -0.9 1\n'
                         'v 1 1 -1\nv 0.9 1 -1\nv 1 0.9 -1\n'
                         'v -0.51008 -1 -1\nv -0.50992 -1 -1\nv -0.51 -0.99995 -1\n'
                         'f 1 2 3\nf 4 5 6\nf 7 8 9\n', encoding='ascii')
        bake_pair(executable, root, scene, ['-r', '4', '-l', '1'], memory=True)
        assert legacy(root / 'slang.bin')[3] == (1, 3, 2)

        # A single slender face spans a 512-wide grid. Its bounding box
        # visits multiple batches even after the empty octants are culled.
        scene = root / 'diagonal.obj'
        scene.write_text('v 0 0 0\nv 1 1 1\nv 0.004 0.003 0\nf 1 2 3\n', encoding='ascii')
        stats = bake_pair(executable, root, scene, ['-r', '512', '-l', '0'])
        triangles, candidates, polygons, batches = stats[9]
        assert triangles == 1 and 32768 < candidates < 512 ** 3 and polygons > 512 and batches > 1, stats

        # Keep the maximum supported depth sparse while exercising 19-bit
        # coordinates and all ancestor tests on two distant leaves.
        scene = root / 'corners.obj'
        scene.write_text('v 0 0 0\nv 0.000003 0 0\nv 0 0.000003 0\n'
                         'v 1 1 1\nv 0.999997 1 1\nv 1 0.999997 1\nf 1 2 3\nf 4 5 6\n', encoding='ascii')
        stats = bake_pair(executable, root, scene, ['-r', '524288', '-l', '0'])
        assert stats[19][0] == 2 and stats[19][2] >= 2, stats

        # All but the last face overlap the first cell. The final distinct face
        # must survive a batch flush, and the per-node merge cap must preserve order.
        scene = root / 'batch.obj'
        scene.write_text('v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 1 1 1\nv 0.9 1 1\nv 1 0.9 1\n'
                         + 'f 1 2 3\n' * 32768 + 'f 4 5 6\n', encoding='ascii')
        stats = bake_pair(executable, root, scene, ['-r', '2', '-l', '0', '--max-polygons-per-node', '1'])
        triangles, candidates, polygons, batches = stats[1]
        assert triangles == polygons == 32769 and candidates >= polygons and batches > 1, stats
        assert legacy(root / 'slang.bin')[3][-1] == 2


if __name__ == '__main__':
    main()
