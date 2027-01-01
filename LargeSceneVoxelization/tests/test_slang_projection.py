"""Compare CPU and Slang bakes of the same scene. Requires a hardware GPU."""
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

from test_visibility_pipeline import extension, geometry, scratch_directory


TABLES = ('ellipsoid', 'visible')
VISIBLE_PIXEL_AREA = (2.0 / 64) ** 2


def compare_bakes(cpu_path, gpu_path, frequency, lods):
    cpu, nodes, depth, counts, node_start, voxel_start = geometry(cpu_path)
    gpu, gpu_nodes, gpu_depth, gpu_counts, _, gpu_start = geometry(gpu_path)
    assert (nodes, depth, counts, voxel_start) == (gpu_nodes, gpu_depth, gpu_counts, gpu_start)
    assert cpu[:voxel_start] == gpu[:voxel_start], 'Grid or octree changed'

    # The ellipsoid tolerance follows ProjectionTests.cpp (in sample hits).
    # Visible area can differ at a raster boundary by one pixel per direction.
    absolute = (2.35619449 * max(1, frequency // 256) / frequency + 1e-6,
                VISIBLE_PIXEL_AREA)
    worst = dict.fromkeys(TABLES, 0.0)
    first = 0
    for level, count in enumerate(counts):
        solid_count = 0
        positive = set()
        for node in range(first, first + count):
            child_base, child_mask, index = struct.unpack_from('<3I', gpu, node_start + node * 12)
            if index == 0xffffffff:
                continue
            start = voxel_start + 176 * index
            assert cpu[start:start + 48] == gpu[start:start + 48], ('ellipsoid', node)
            solid_count += 1
            expected = struct.unpack_from('<32f', cpu, start + 48)
            actual = struct.unpack_from('<32f', gpu, start + 48)
            for k, (ref, value) in enumerate(zip(expected, actual)):
                table = k // 16
                name = TABLES[table]
                if value > 0:
                    positive.add(name)
                error = abs(ref - value)
                tolerance = absolute[table]
                assert math.isfinite(value) and error <= tolerance, (name, level, node, k % 16, ref, value, tolerance)
                if level == depth:
                    worst[name] = max(worst[name], error)
        if level >= depth - lods:
            assert solid_count and positive == set(TABLES), ('missing projection results', level, positive)
        first += count
    return counts[-1], worst


def bake_pair(executable, scene, root, options, threads=1):
    sampling = {}
    for backend in ('cpu', 'slang'):
        command = [str(executable), str(scene), '--projection-backend', backend, '-t', str(threads),
                   '--tmp-dir', str(root / 'cache'), '--clean', '-o', str(root / (backend + '.bin')), *options]
        run = subprocess.run(command, cwd=root, capture_output=True, text=True, errors='replace')
        assert run.returncode == 0, run.stdout + run.stderr
        if '--timings' in options and '--visibility-bitmask' in options:
            sampling[backend] = re.findall(r'mask candidates=(\d+), retained samples=(\d+).*?invalid lobes=(\d+)/(\d+)', run.stdout)
    assert '[Slang device]' in run.stdout + run.stderr, 'GPU device was not initialized'
    dispatches = [(int(n), int(b), int(c)) for n, b, c in re.findall(
        r'\[Slang\] projected (\d+) nodes in (\d+) batches; (\d+) oversized nodes used CPU', run.stdout)]
    assert any(n > 0 and b > 0 for n, b, _ in dispatches), 'No GPU batches reported: ' + run.stdout
    visible = [(int(n), int(m), int(b)) for n, m, b in re.findall(
        r'\[Slang\] visible materials=(\d+), visibility masks=(\d+), visibility batches=(\d+)', run.stdout)]
    with_masks = '--no-visibility-bitmask' not in options
    if with_masks and 'GPU lacks FP64' in run.stdout:
        assert not visible
    else:
        assert visible == [
            (n, n if with_masks else 0, b) for n, b, _ in dispatches if n], (visible, dispatches)
    if sampling:
        assert sampling['cpu'] == sampling['slang'] and any(int(s[1]) for s in sampling['slang']), sampling
    return dispatches


def compare_extensions(root, lods, with_masks):
    # Each backend fingerprints its own geometry file and mask. Compare decoded
    # records, allowing roundoff in the parallel reduction of visible texels.
    cpu, cpu_masks = extension(root / 'cpu.bin', lods, with_masks)
    gpu, gpu_masks = extension(root / 'slang.bin', lods, with_masks)
    assert len(cpu) == len(gpu)
    for node, (ref, actual) in enumerate(zip(cpu, gpu)):
        assert ref.area == actual.area and ref.lobes.keys() == actual.lobes.keys(), ('surface area or source slots', node)
        for source in ref.lobes:
            expected = struct.unpack('<11f', ref.lobes[source])
            observed = struct.unpack('<11f', actual.lobes[source])
            for field, (a, b) in enumerate(zip(expected, observed)):
                assert math.isclose(a, b, abs_tol=5e-5, rel_tol=1e-5), ('visible lobe', node, source, field, a, b)
    assert cpu_masks == gpu_masks, 'Visibility sample identity or occlusion changed on the fixture'


def check_layered_material(executable, root):
    # The two parallel surfaces share one voxel, with a different color nearest
    # to each principal view. Occlusion also leaves a mix of clear and set bits.
    (root / 'layers.mtl').write_text(
        'newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n', encoding='ascii')
    scene = root / 'layers.obj'
    scene.write_text('mtllib layers.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n'
                     'v 0 0 0.125\nv 1 0 0.125\nv 0 1 0.125\n'
                     'usemtl red\nf 1 2 3\nusemtl blue\nf 4 5 6\n', encoding='ascii')
    bake_pair(executable, scene, root, ['-r', '1', '-s', '64', '-l', '0', '--visibility-bitmask', '--timings'])
    compare_extensions(root, 0, True)
    material, masks = extension(root / 'slang.bin', 0)
    lobes = [struct.unpack('<11f', raw) for raw in material[0].lobes.values()]
    front, = [l for l in lobes if l[0] > 0 and l[3] > 0.99]
    back, = [l for l in lobes if l[0] > 0 and l[3] < -0.99]
    assert front[7] > front[5] and back[5] > back[7], 'Front/back material ownership changed'
    assert any(0 < w < 0xffffffff for w in struct.unpack_from('<16I', masks))


def check_close_layers(executable, root):
    # All ten triangles fit inside the old 1e-5 depth bias. Adjacent layers
    # are 2^-21 voxel edges apart, so a ray can still resolve each gap.
    scene = root / 'close-layers.obj'
    lines = ['vn 0 0 1']
    for i in range(10):
        z = 512 + i / 2048
        lines.extend([f'v 128 128 {z}', f'v 896 128 {z}', f'v 128 896 {z}'])
        start = 3 * i + 1
        lines.append(f'f {start}//1 {start+1}//1 {start+2}//1')
    scene.write_text('\n'.join(lines) + '\n', encoding='ascii')
    bake_pair(executable, scene, root, ['--grid-layout', '0', '0', '0', '1024', '1', '1', '1',
                                      '-s', '64', '-l', '0', '--visibility-bitmask', '--timings'])
    compare_extensions(root, 0, True)
    material, masks = extension(root / 'slang.bin', 0)
    assert len(material) == 1 and sorted(material[0].lobes) == [2, 3]
    # Compact slot 0 (+Z) can sample only the top layer, slot 1 (-Z) only
    # the bottom. The inward rays on each layer must hit its neighbor.
    *directions, metadata = struct.unpack('<17I', masks)
    assert metadata == 0x030c
    assert all(directions[d] == 0x0000ffff for d in (5, 6, 9, 10)), directions
    assert all(directions[d] == 0xffff0000 for d in (0, 3, 12, 15)), directions


def check_oversized_node(executable, root):
    # Put 16,385 overlapping faces in one voxel, and a single face in a second
    # voxel. Both the CPU fallback and a real GPU dispatch must run in this bake.
    scene = root / 'oversized.obj'
    scene.write_text('v 0 0 0\nv 0.13 0 0\nv 0 0.11 0.02\nv 0.94 1 1\nv 1 0.93 1\nv 1 1 0.91\n'
                     + 'f 1 2 3\n' * 16385 + 'f 4 5 6\n', encoding='ascii')
    dispatches = bake_pair(executable, scene, root, ['-r', '2', '-s', '256', '-l', '0', '--visibility-bitmask'])
    assert dispatches == [(1, 1, 1)], dispatches
    cpu, nodes, _, _, _, start = geometry(root / 'cpu.bin')
    gpu = geometry(root / 'slang.bin')[0]
    assert cpu[:start] == gpu[:start]
    # Only the overlapping polygons have a summed area greater than one.
    cpu_material, cpu_masks = extension(root / 'cpu.bin', 0)
    index, = [i for i, record in enumerate(cpu_material) if record.area > 1]
    dense = start + index * 176
    for offset in (48, 112):
        assert max(struct.unpack_from('<16f', cpu, dense + offset)) > 0
    assert cpu[dense:dense + 176] == gpu[dense:dense + 176], 'Oversized voxel differs from its CPU bake'
    gpu_material, gpu_masks = extension(root / 'slang.bin', 0)
    assert cpu_material[index] == gpu_material[index]
    assert cpu_masks[index*68:(index+1)*68] == gpu_masks[index*68:(index+1)*68]
    print('oversized.obj: 1 CPU fallback and 1 GPU node, fallback record is bit-exact')


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    scene = (Path(sys.argv[3]) if len(sys.argv) > 3 else
             Path(__file__).resolve().parents[2] / 'Scene/SimplePlane/simpleplane.fbx').resolve()
    work.mkdir(parents=True, exist_ok=True)
    with scratch_directory(work) as root:
        # 67 samples also exercises a partially filled sampling workgroup.
        frequency = 67
        for resolution, lods, extra in [(32, 1, ['--no-visibility-bitmask']),
                                        (8, 0, ['--in-memory', '--no-visibility-bitmask']),
                                        (8, 1, ['--visibility-bitmask'])]:
            options = ['--min-resolution', str(resolution), '-s', str(frequency), '-l', str(lods), *extra]
            dispatches = bake_pair(executable, scene, root, options, threads=2 if resolution == 32 else 1)
            if resolution == 32 and len(sys.argv) == 3:
                assert any(b > 1 for _, b, _ in dispatches), 'Expected a multi-batch scene'
            leaves, errors = compare_bakes(root / 'cpu.bin', root / 'slang.bin', frequency, lods)
            with_masks = '--no-visibility-bitmask' not in extra
            compare_extensions(root, lods, with_masks)
            if not with_masks:
                assert not (root / 'slang.bin.vbm').exists()
            pipeline = 'memory' if '--in-memory' in extra else 'disk'
            summary = ', '.join(f'{name}={value:.8g}' for name, value in errors.items())
            print(f'{scene.name} {pipeline} LOD{lods}: {leaves} leaves, max leaf error {summary}')
        check_layered_material(executable, root)
        check_close_layers(executable, root)
        check_oversized_node(executable, root)


if __name__ == '__main__':
    main()
