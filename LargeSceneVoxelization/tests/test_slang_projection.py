"""Compare CPU and Slang bakes of the same scene. Requires a hardware GPU."""
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

from test_visibility_pipeline import extension, legacy, scratch_directory


def compare_bakes(cpu_path, gpu_path, frequency, approximate):
    cpu, nodes, depth, counts, node_start, voxel_start = legacy(cpu_path)
    gpu, gpu_nodes, gpu_depth, gpu_counts, _, gpu_start = legacy(gpu_path)
    assert (nodes, depth, counts, voxel_start) == (gpu_nodes, gpu_depth, gpu_counts, gpu_start)
    assert cpu[:voxel_start] == gpu[:voxel_start], 'Grid or octree changed'

    # Match the reference tolerance in ProjectionTests.cpp, expressed in sample hits.
    tolerance = 2.35619449 * max(1, frequency // 256) / frequency + 1e-6
    worst = 0.0
    first = 0
    for level, count in enumerate(counts):
        solid_count = 0
        positive = False
        for node in range(first, first + count):
            child_base, child_mask, index = struct.unpack_from('<3I', gpu, node_start + node * 12)
            start = voxel_start + 420 * index
            area = struct.unpack_from('<f', cpu, start + 176)[0]
            # Area-zero nodes have no fitted ellipsoid (the in-memory path leaves
            # those bytes unspecified). Other fields are still defined there.
            geometry_end = start + (228 if area > 0 else 180)
            assert cpu[start:geometry_end] == gpu[start:geometry_end], ('material or geometry', node)
            assert cpu[start + 292:start + 420] == gpu[start + 292:start + 420], ('polygon projection', node)
            expected = struct.unpack_from('<16f', cpu, start + 228)
            actual = struct.unpack_from('<16f', gpu, start + 228)
            assert all(math.isfinite(value) for value in actual)
            solid_count += int(area > 0)
            positive |= any(value > 0 for value in actual)
            error = max(abs(a - b) for a, b in zip(expected, actual))
            if approximate and level == depth - 1:
                # The parent table sums the child tables. Require the GPU bake to
                # incorporate the GPU results and account for their combined error.
                children = bin(child_mask).count('1')
                total = [0.0] * 16
                for child in range(child_base, child_base + children):
                    child_index = struct.unpack_from('<I', gpu, node_start + child * 12 + 8)[0]
                    child_map = struct.unpack_from('<16f', gpu, voxel_start + 420 * child_index + 228)
                    total = [a + b for a, b in zip(total, child_map)]
                assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(actual, total))
                assert error <= tolerance * children + 1e-6, (level, node, error)
            else:
                assert error <= tolerance, (level, node, error, tolerance)
                worst = max(worst, error)
        if level >= depth - 1:
            assert solid_count and positive, ('missing projection results', level)
        first += count
    return counts[-1], worst


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    scene = (Path(sys.argv[3]) if len(sys.argv) > 3 else
             Path(__file__).resolve().parents[2] / 'Scene/SimplePlane/simpleplane.fbx').resolve()
    work.mkdir(parents=True, exist_ok=True)
    with scratch_directory(work) as root:
        # 67 samples also exercises a partially filled sampling workgroup.
        frequency = 67
        for mode, extra in [('approximate', []), ('brute-force', []), ('approximate', ['--in-memory'])]:
            # Use a larger first bake to cover staging-buffer reuse and a partial last batch.
            resolution = 32 if mode == 'approximate' and not extra else 8
            for backend in ('cpu', 'slang'):
                command = [str(executable), str(scene), '--projection-backend', backend,
                           '--min-resolution', str(resolution), '-t', '1', '-s', str(frequency),
                           '-l', '1', '--lod-mode', mode, '--tmp-dir', str(root / 'cache'),
                           '--clean', '-o', str(root / (backend + '.bin')), *extra]
                if mode == 'brute-force':
                    command.append('--visibility-bitmask')
                run = subprocess.run(command, cwd=root, capture_output=True, text=True, errors='replace')
                assert run.returncode == 0, run.stdout + run.stderr
                if backend == 'slang':
                    assert '[Slang projection]' in run.stdout + run.stderr, 'GPU device was not initialized'
                    dispatches = re.findall(r'primitive projection: (\d+) nodes, (\d+) batch', run.stdout)
                    assert dispatches and all(int(n) > 0 and int(b) > 0 for n, b in dispatches), 'No GPU batches reported'
                    if resolution == 32 and len(sys.argv) == 3:
                        assert any(int(b) > 1 for _, b in dispatches), 'Expected a multi-batch scene'
            leaves, error = compare_bakes(root / 'cpu.bin', root / 'slang.bin', frequency, mode == 'approximate')
            if mode == 'brute-force':
                # Validate each sidecar fingerprint against the corresponding .bin,
                # then compare the material and visibility payloads.
                assert extension(root / 'cpu.bin', 1) == extension(root / 'slang.bin', 1)
            pipeline = 'memory' if extra else 'disk'
            print(f'{scene.name} {pipeline} {mode}: {leaves} leaves, max sampled projection error {error:.8g}')


if __name__ == '__main__':
    main()
