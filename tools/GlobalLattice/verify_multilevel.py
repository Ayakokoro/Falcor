"""Compare GPU dyadic FCC refinement to a sum of unrefined CPU M6 fields.

Run python -B tools/GlobalLattice/verify_multilevel.py after a Release build.
Random node coefficients isolate the refinement from convolution and RNG.
"""
import os
import sys

import numpy as np
from basis import box
from verify_gpu import ROOT, SHADERS


MERGE = f'#include "{SHADERS}/FCCRefine.slang"\n' + """
StructuredBuffer<float> gParent;
StructuredBuffer<float2> gNodes;
RWStructuredBuffer<float> gMerged;
uniform uint4 gFine, gCoarse;
uniform float gEll;

[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID)
{
    uint i = t.x;
    if (i >= gFine.x * gFine.y * gFine.z) return;
    uint yz = i / gFine.x, y = yz % gFine.y, z = yz / gFine.y;
    int3 p = int3(2 * (i % gFine.x) + ((y + z) & 1), y, z) - 2;
    float2 node = gNodes[i];
    float value = node.x * fccLevelWeight(node.y, gEll);
    if (gCoarse.x > 0) value += fccCoarseValue(p, gCoarse, gParent);
    gMerged[gFine.w + i] = value;
}
"""


EVALUATE = f'#include "{SHADERS}/FCCBasis.slang"\n' + """
StructuredBuffer<float> gCoefficients;
StructuredBuffer<float3> gPoints;
RWStructuredBuffer<float4> gResults;
uniform uint4 gGrid;
uniform float gPitch;

[numthreads(32, 1, 1)]
void main(uint3 t : SV_DispatchThreadID)
{
    float3 q = gPoints[t.x];
    int3 base = int3(floor(q));
    int odd = (base.x + base.y + base.z) & 1;
    int s = 1 - 2 * odd;
    base += odd;
    float3 local = (q - float3(base)) * s;
    int region = fccRegion(local);
    float w[16];
    [loop] for (int j = 0; j < 16; ++j)
    {
        uint3 p = uint3(base + s * fccOffset(region, j) + 2);
        w[j] = gCoefficients[gGrid.w + (p.x >> 1) + gGrid.x * (p.y + gGrid.y * p.z)];
    }
    FCCPiece piece = fccAssemble(region, w);
    float4 jet = piece.eval(local);
    gResults[t.x] = float4(jet.x, jet.yzw * (s / gPitch));
}
"""


PITCH = .5 / np.sqrt(2)
SIZE = np.array([32, 13.5, 9])


def probes(rng):
    # Include both parities, FCC diagonal faces and the outermost grid faces.
    p = rng.integers(0, (16 * SIZE).astype(int) + 1, size=(128, 3)) / 16.
    p[:8] = np.indices((2, 2, 2)).reshape(3, -1).T * SIZE
    p[8:16] = [(1, 1, 1), (2, 2, 2), (.5, .25, .25), (31, 13, 9),
               (15, 0, 0), (7, 4, 4), (1.5, 8.25, 2.75), (0, 1, 2)]
    return p


def layer(level, count, rng):
    scale = 2**level
    nx, ny, nz = np.ceil(SIZE / scale).astype(int) + 5
    nx = (nx + 1) // 2
    z, y, i = np.indices((nz, ny, nx)).reshape(3, -1)
    x = (2*i + (y+z) % 2 - 2) * scale + (scale-1)
    # The first and last quarters are pure scales. The middle spans all pairs.
    blend = np.clip(2*x / SIZE[0] - .5, 0., 1.)
    ell = np.exp2((count-1) * blend)
    a = rng.standard_normal(len(x)) * (.5 + .25 * np.cos(y * scale))
    # Nonzero offsets test the packed layout used for multiple objects.
    return (int(nx), int(ny), int(nz), 7+level), np.column_stack((a, ell)).astype('f4')


def stencil(points, level):
    scale = 2**level
    q = (points - [scale-1, 0, 0]) / scale
    cube = np.indices((4, 4, 4)).reshape(3, -1).T - 1
    sites = np.floor(q).astype(int)[:, None, :] + cube
    sites = sites[sites.sum(2) % 2 == 0].reshape(len(q), 32, 3)
    # Use the M6 volume definition. With dyadic queries, three forward
    # differences stay in the same cubic even at a knot, as in verify_gpu.py.
    den = 128 * scale
    d = ((q[:, None, :] - sites) * den).astype(np.int64)
    f = box(d, den)
    grad = [(-11*f + 18*box(d+a, den) - 9*box(d+2*a, den) + 2*box(d+3*a, den))
            * (den / (6*scale*PITCH)) for a in np.eye(3, dtype=np.int64)]
    return sites + 2, np.stack((f, *grad), axis=-1)


def reference(layers, stencils):
    total = 0
    for level, ((nx, ny, nz, _), nodes) in enumerate(layers):
        p, jet = stencils[level]
        assert np.all(p >= 0) and np.all(p < [2*nx, ny, nz])
        a, ell = nodes.astype(float).T
        # Project target inverse squared length onto the active scale pair.
        lo = np.exp2(np.floor(np.log2(ell)))
        short = np.clip((ell**-2 - (.5/lo)**2) / (.75/lo**2), 0., 1.)
        weight = np.where(lo == 2**level, short, np.where(2*lo == 2**level, 1-short, 0.))
        field = (a * np.sqrt(weight)).reshape(nz, ny, nx)
        coeff = field[p[..., 2], p[..., 1], p[..., 0] // 2]
        total += np.einsum('ij,ijk->ik', coeff, jet)
    return total


def main():
    release = ROOT / 'build/windows-vs2022/bin/Release'
    os.environ['PATH'] = str(release) + os.pathsep + os.environ['PATH']
    sys.path.insert(0, str(release / 'python'))
    dll_directory = os.add_dll_directory(str(release))
    import falcor as f

    device = f.Device(type=f.DeviceType.D3D12)
    merge = f.ComputePass(device, string=MERGE, cs_entry='main')
    evaluate = f.ComputePass(device, string=EVALUATE, cs_entry='main')

    def buffer(width, count, data=None):
        flags = f.ResourceBindFlags.ShaderResource
        if data is None:
            flags |= f.ResourceBindFlags.UnorderedAccess
        buf = device.create_structured_buffer(struct_size=4*width, element_count=count, bind_flags=flags)
        if data is not None:
            buf.from_numpy(data.astype('f4'))
        return buf

    rng = np.random.default_rng(20261227)
    points = probes(rng)
    stencils = [stencil(points, level) for level in range(5)]
    for count in [1, 2, 3, 5]:
        layers = [layer(level, count, rng) for level in range(count)]
        parent = buffer(1, 1, np.zeros(1))
        shape = (0, 0, 0, 0)
        for level in reversed(range(count)):
            grid, nodes = layers[level]
            child = buffer(1, grid[3] + len(nodes))
            args = merge.globals
            args.gFine, args.gCoarse = f.uint4(*grid), f.uint4(*shape)
            args.gEll = float(2**level)
            args.gNodes = buffer(2, len(nodes), nodes)
            args.gParent, args.gMerged = parent, child
            merge.execute(threads_x=len(nodes))
            shape, parent = grid, child
        args = evaluate.globals
        args.gGrid, args.gPitch = f.uint4(*shape), float(PITCH)
        args.gCoefficients = parent
        args.gPoints = buffer(3, len(points), points)
        output = buffer(4, len(points))
        args.gResults = output
        evaluate.execute(threads_x=len(points))
        actual = output.to_numpy().view('f4').reshape(-1, 4)
        expected = reference(layers, stencils)
        err = np.abs(actual - expected)
        print(f'{count} levels, {len(points)} probes, max absolute error '
              f'value {err[:, 0].max():.3g}, gradient {err[:, 1:].max():.3g}')
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)


if __name__ == '__main__':
    main()
