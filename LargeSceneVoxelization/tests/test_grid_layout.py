"""Exercise the grid and octree fields consumed by RayMarchingPass."""
import math
from pathlib import Path
import struct
import subprocess
import sys

from test_visibility_pipeline import extension, geometry, scratch_directory


def check_blocks(executable, root):
    # A cross-boundary triangle, an isolated triangle, and a face in the X split plane.
    model = root / 'split.obj'
    model.write_text('v -1 -0.4 0\nv 1 -0.4 0\nv 0 0.4 0\n'
                     'v -0.95 -0.1 0.1\nv -0.72 -0.1 0.1\nv -0.78 0.1 0.1\n'
                     'v 0 -0.2 -0.1\nv 0 -0.2 0.1\nv 0 0.2 0.1\n'
                     'vn 0 0 1\nvn -1 0 0\nf 1//1 2//1 3//1\nf 4//1 5//1 6//1\nf 7//2 8//2 9//2\n')
    cmd = [str(executable), str(model), '-s', '8', '-l', '3', '-t', '2',
           '--clip-tile-size', '8', '--no-visibility-bitmask', '--tmp-dir', str(root/'tiles'), '--clean']

    def bake(label, args, layout=('-r', '32')):
        output = root / (label + '.bin')
        subprocess.run(cmd + ['-o', str(output), *layout] + args, check=True)
        data, _, depth, _, start, base = geometry(output)
        materials, _ = extension(output, 3, False)
        values = {}
        def visit(index, path):
            first, mask, slot = struct.unpack_from('<3I', data, start + 12*index)
            if slot != 0xffffffff:
                values[path] = (data[base+176*slot:base+176*(slot+1)], materials[slot])
            for j in range(8):
                if mask & (1 << j):
                    visit(first, path+(j,))
                    first += 1
        visit(0, ())
        return values, struct.unpack_from('<3f', data), struct.unpack_from('<f', data, 12)[0], depth

    all_nodes, origin, pitch, depth = bake('full', [])
    fixed = ['--grid-layout', *map(str, origin), str(pitch), '32', '32', '32']
    for j in sorted({key[0] for key in all_nodes}):
        xyz = [(j >> k) & 1 for k in range(3)]
        block = ['--grid-block', '2', *map(str, xyz)]
        part, lo, step, level = bake('block'+str(j), block)
        assert bake('fixed'+str(j), block, fixed) == (part, lo, step, level)
        assert depth == level + 1 and step == pitch
        assert all(math.isclose(a + b*16*pitch, c, abs_tol=1e-6) for a,b,c in zip(origin, xyz, lo))
        assert part == {key[1:]: v for key,v in all_nodes.items() if key[0] == j}
    for args in (['3','0','0','0'], ['2','2','0','0'], ['8','0','0','0']):
        for layout in (['-r', '32'], fixed):
            assert subprocess.run(cmd + layout + ['--grid-block', *args], cwd=root).returncode != 0
    rectangular = fixed[:-1] + ['64']
    assert subprocess.run(cmd + rectangular + ['--grid-block', '2', '0', '0', '0'], cwd=root).returncode != 0


def check_layout(executable, root, extent, options, expected_counts, expected_depth, explicit_pitch=None):
    # Two small triangles at opposite corners give a known root child mask and
    # keep 1024-wide test grids sparse. Translate the model to check gridMin.
    low = (-3.0, 5.0, 11.0)
    high = tuple(lo + size for lo, size in zip(low, extent))
    vertices = [low, (low[0] + 0.001, low[1], low[2]), (low[0], low[1] + 0.001, low[2]),
                high, (high[0] - 0.001, high[1], high[2]), (high[0], high[1] - 0.001, high[2])]
    model = root / 'corners.obj'
    model.write_text(''.join(f'v {x} {y} {z}\n' for x, y, z in vertices) +
                     'vn 0 0 1\nf 1//1 2//1 3//1\nf 4//1 5//1 6//1\n', encoding='ascii')
    output = root / 'corners.bin'
    subprocess.run([str(executable), str(model), '-o', str(output), '-s', '8', '-t', '1',
                    '--tmp-dir', str(root / 'cache'), '--clean', *options], check=True)

    data, _, depth, _, node_start, _ = geometry(output)
    origin = struct.unpack_from('<3f', data, 0)
    spacing = struct.unpack_from('<3f', data, 12)
    counts = struct.unpack_from('<3I', data, 24)
    assert counts == expected_counts and depth == expected_depth, (counts, depth)
    expected_spacing = explicit_pitch or (1.02 * max(size / n for size, n in zip(extent, counts)))
    assert spacing[0] == spacing[1] == spacing[2] and math.isclose(spacing[0], expected_spacing, rel_tol=1e-6), spacing
    for axis in range(3):
        center = origin[axis] + 0.5 * counts[axis] * spacing[axis]
        assert math.isclose(center, (low[axis] + high[axis]) / 2, abs_tol=2e-6), (origin, center)

    # A short axis stops exactly at the root's first split. The upper
    # triangle must therefore only set octant bits on full-length axes.
    upper_octant = sum(1 << axis for axis, n in enumerate(counts) if n == 1 << depth)
    _, child_mask, _ = struct.unpack_from('<3I', data, node_start)
    assert child_mask == 1 | (1 << upper_octant), (counts, depth, child_mask)


def main():
    executable = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    with scratch_directory(work) as root:
        check_blocks(executable, root)
        minimum = ['--min-resolution', '512']
        check_layout(executable, root, (1, 1, 1.1), minimum, (512, 512, 512), 9)
        check_layout(executable, root, (1, 1, 2), minimum, (512, 512, 1024), 10)
        check_layout(executable, root, (2, 1, 1), minimum + ['--in-memory'], (1024, 512, 512), 10)
        check_layout(executable, root, (2, 2, 1), minimum, (1024, 1024, 512), 10)
        check_layout(executable, root, (1, 4, 1), minimum, (512, 1024, 512), 10)
        check_layout(executable, root, (1, 1, 1), ['--min-resolution', '1'], (1, 1, 1), 1)
        check_layout(executable, root, (1, 1, 2), ['-r', '5'], (8, 8, 8), 3)

        # The upper triangle lies on the outer face. It must enter the last
        # valid cell, including when a short axis has just one layer.
        fixed = ['--grid-layout', '-3', '5', '11', '.25', '8', '1', '8']
        for mode in ([], ['--in-memory']):
            check_layout(executable, root, (2, .25, 2), fixed + mode, (8, 1, 8), 3, explicit_pitch=.25)
        for invalid in (['--min-resolution', '0'], ['--min-resolution', '3'], [*minimum, '-r', '8'],
                        fixed + minimum, fixed[:-1], fixed[:-1] + ['3'], fixed[:-1] + ['2']):
            run = subprocess.run([str(executable), str(root / 'corners.obj'), *invalid], cwd=root)
            assert run.returncode != 0, invalid


if __name__ == '__main__':
    main()
