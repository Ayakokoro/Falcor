"""Compare CPU and Slang bakes of the same scene. Requires a hardware GPU."""
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

from test_visibility_pipeline import extension, legacy, scratch_directory


TABLES = ('ellipsoid', 'visible', 'total')
VISIBLE_PIXEL_AREA = (2.0 / 64) ** 2


def compare_bakes(cpu_path, gpu_path, frequency, approximate):
    cpu, nodes, depth, counts, node_start, voxel_start = legacy(cpu_path)
    gpu, gpu_nodes, gpu_depth, gpu_counts, _, gpu_start = legacy(gpu_path)
    assert (nodes, depth, counts, voxel_start) == (gpu_nodes, gpu_depth, gpu_counts, gpu_start)
    assert cpu[:voxel_start] == gpu[:voxel_start], 'Grid or octree changed'

    # The ellipsoid tolerance follows ProjectionTests.cpp (in sample hits).
    # Visible area can differ at a raster boundary by one pixel per direction.
    # Total area sums projected polygons and has only floating-point error.
    absolute = (2.35619449 * max(1, frequency // 256) / frequency + 1e-6,
                VISIBLE_PIXEL_AREA, 1e-6)
    worst = dict.fromkeys(TABLES, 0.0)
    first = 0
    for level, count in enumerate(counts):
        solid_count = 0
        positive = set()
        for node in range(first, first + count):
            child_base, child_mask, index = struct.unpack_from('<3I', gpu, node_start + node * 12)
            if index == 0xffffffff:
                continue
            start = voxel_start + 420 * index
            area = struct.unpack_from('<f', cpu, start + 176)[0]
            # Area-zero nodes have no fitted ellipsoid (the in-memory path leaves
            # those bytes unspecified). Other fields are still defined there.
            geometry_end = start + (228 if area > 0 else 180)
            assert cpu[start:geometry_end] == gpu[start:geometry_end], ('material or geometry', node)
            solid_count += int(area > 0)
            expected = struct.unpack_from('<48f', cpu, start + 228)
            actual = struct.unpack_from('<48f', gpu, start + 228)
            contributors = 1
            if approximate and level == depth - 1:
                contributors = bin(child_mask).count('1')
                assert contributors > 0
                child_maps = []
                for child in range(child_base, child_base + contributors):
                    child_index = struct.unpack_from('<I', gpu, node_start + child * 12 + 8)[0]
                    child_maps.append(struct.unpack_from('<48f', gpu, voxel_start + 420 * child_index + 228))
                for k, child_values in enumerate(zip(*child_maps)):
                    assert math.isclose(actual[k], sum(child_values), rel_tol=1e-6, abs_tol=1e-6), (
                        'parent sum', TABLES[k // 16], node, k % 16)
            for k, (ref, value) in enumerate(zip(expected, actual)):
                table = k // 16
                name = TABLES[table]
                if value > 0:
                    positive.add(name)
                error = abs(ref - value)
                tolerance = contributors * absolute[table]
                if name == 'total':
                    tolerance += 2e-5 * abs(ref)
                assert math.isfinite(value) and error <= tolerance, (name, level, node, k % 16, ref, value, tolerance)
                if level == depth:
                    worst[name] = max(worst[name], error)
        if level >= depth - 1:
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
    with_masks = '--visibility-bitmask' in options
    if with_masks and 'GPU lacks FP64' in run.stdout:
        assert not visible
    elif with_masks or '--visible-material' in options:
        assert visible == [
            (n, n if with_masks else 0, b) for n, b, _ in dispatches if n], (visible, dispatches)
    else:
        assert not visible
    if sampling:
        assert sampling['cpu'] == sampling['slang'] and any(int(s[1]) for s in sampling['slang']), sampling
    return dispatches


def compare_extensions(root, lods, with_masks):
    # Each backend fingerprints its own legacy file and mask. Compare decoded
    # records, allowing roundoff in the parallel reduction of visible texels.
    cpu, cpu_masks = extension(root / 'cpu.bin', lods, with_masks)
    gpu, gpu_masks = extension(root / 'slang.bin', lods, with_masks)
    record = struct.Struct('<89fI')
    for node, (ref, actual) in enumerate(zip(record.iter_unpack(cpu), record.iter_unpack(gpu))):
        assert ref[-2:] == actual[-2:], ('surface area or baked flag', node)
        for field in range(88):
            assert math.isclose(ref[field], actual[field], abs_tol=5e-5, rel_tol=1e-5), (
                'visible lobe', node, field, ref[field], actual[field])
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
    lobes = [struct.unpack_from('<11f', material, i * 44) for i in range(8)]
    front, = [l for l in lobes if l[0] > 0 and l[3] > 0.99]
    back, = [l for l in lobes if l[0] > 0 and l[3] < -0.99]
    assert front[7] > front[5] and back[5] > back[7], 'Front/back material ownership changed'
    assert any(0 < w < 0xffffffff for w in struct.unpack_from('<16I', masks))


def check_oversized_node(executable, root):
    # Put 16,385 overlapping faces in one voxel, and a single face in a second
    # voxel. Both the CPU fallback and a real GPU dispatch must run in this bake.
    scene = root / 'oversized.obj'
    scene.write_text('v 0 0 0\nv 0.13 0 0\nv 0 0.11 0.02\nv 0.94 1 1\nv 1 0.93 1\nv 1 1 0.91\n'
                     + 'f 1 2 3\n' * 16385 + 'f 4 5 6\n', encoding='ascii')
    dispatches = bake_pair(executable, scene, root, ['-r', '2', '-s', '256', '-l', '0', '--visibility-bitmask'])
    assert dispatches == [(1, 1, 1)], dispatches
    cpu, nodes, _, _, _, start = legacy(root / 'cpu.bin')
    gpu = legacy(root / 'slang.bin')[0]
    assert cpu[:start] == gpu[:start]
    # Only the overlapping polygons have a summed area greater than one.
    dense, = [start + 420 * i for i in range(nodes) if struct.unpack_from('<f', cpu, start + 420 * i + 176)[0] > 1]
    for offset in (228, 292, 356):
        assert max(struct.unpack_from('<16f', cpu, dense + offset)) > 0
    assert cpu[dense:dense + 420] == gpu[dense:dense + 420], 'Oversized voxel differs from its CPU bake'
    index = (dense - start) // 420
    cpu_material, cpu_masks = extension(root / 'cpu.bin', 0)
    gpu_material, gpu_masks = extension(root / 'slang.bin', 0)
    for ref, actual, stride in ((cpu_material, gpu_material, 360), (cpu_masks, gpu_masks, 68)):
        assert ref[index*stride:(index+1)*stride] == actual[index*stride:(index+1)*stride]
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
        for mode, extra in [('approximate', []), ('approximate', ['--in-memory']), ('brute-force', [])]:
            # Multiple workers share the GPU queue and flush their own partial batches.
            resolution = 32 if mode == 'approximate' and not extra else 8
            options = ['--min-resolution', str(resolution), '-s', str(frequency), '-l', '1', '--lod-mode', mode, *extra]
            if mode == 'brute-force':
                options.append('--visibility-bitmask')
            elif extra:
                options.append('--visible-material')
            dispatches = bake_pair(executable, scene, root, options, threads=2 if resolution == 32 else 1)
            if resolution == 32 and len(sys.argv) == 3:
                assert any(b > 1 for _, b, _ in dispatches), 'Expected a multi-batch scene'
            leaves, errors = compare_bakes(root / 'cpu.bin', root / 'slang.bin', frequency, mode == 'approximate')
            if mode == 'brute-force':
                compare_extensions(root, 1, True)
            elif extra:
                compare_extensions(root, 0, False)
                assert not (root / 'slang.bin.vbm').exists()
            pipeline = 'memory' if extra else 'disk'
            summary = ', '.join(f'{name}={value:.8g}' for name, value in errors.items())
            print(f'{scene.name} {pipeline} {mode}: {leaves} leaves, max leaf error {summary}')
        check_layered_material(executable, root)
        check_oversized_node(executable, root)


if __name__ == '__main__':
    main()
