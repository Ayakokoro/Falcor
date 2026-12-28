"""Run python -B tools/GlobalLattice/verify_gpu.py after a Falcor Release build.

Check direct FCC noise and world gradients against the box-spline definition.
"""
import os
from pathlib import Path
import sys

import numpy as np
from basis import box, lattice


ROOT = Path(__file__).resolve().parents[2]
SHADERS = (ROOT / "Source/RenderPasses/LatticeGPIS").as_posix()
SOURCE = f'''
#include "{SHADERS}/GPISCameraRay.slang"
struct Field {{ float4 clipLevels[2]; }};
static const Field gField = {{ {{ float4(-.5, .25, -.75, 1), float4(.5, -.25, .75, 1) }} }};
float2 rcParametersLocal(float3 p, uint id) {{ return float2(.75, 1); }}
#include "{SHADERS}/FCCNoise.slang"

StructuredBuffer<float4> gPoints;
RWStructuredBuffer<float4> gResults;
uniform uint gSeed;
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    float4 p = gPoints[tid.x];
    float3 anchor;
    float scale;
    FCCStencil stencil = {{}};
    float3 local = p.xyz - gField.clipLevels[uint(p.w)].xyz;
    FCCPiece piece = fccPieceAt(local, uint(p.w), gSeed, stencil, anchor, scale);
    float4 f = piece.eval((local - anchor) * scale);
    gResults[tid.x] = float4(f.x, f.yzw * scale);
}}
'''


def hash32(x):
    x = (x ^ (x >> 16)) * 0x7feb352d
    x = (x ^ (x >> 15)) * 0x846ca68b
    return x ^ (x >> 16)


def coefficients(sites, ids, taps, seed):
    h = hash32(seed ^ ((ids.astype(np.uint32) + 1) * 0xa511e9b3))[:, None, None]
    for axis in range(3):
        pos = sites[:, :, None, axis] + taps[:, axis].astype(np.int64)
        h = hash32(h ^ pos.astype(np.uint32))
    u, v = [((hash32(h ^ salt) >> 9) + .5) / 2**23 for salt in (0x9e3779b9, 0xbb67ae85)]
    return .75 * (np.sqrt(-2*np.log(u)) * np.cos(2*np.pi*v)) @ taps[:, 3].astype(float)


def reference(q, ids, taps, pitch, seed):
    # Enumerate all 32 even sites in the support cube, independently of the
    # GPU tetrahedron selection, reflection and 16-site assembly.
    cube = np.indices((4, 4, 4)).reshape(3, -1).T - 1
    sites = np.floor(q).astype(np.int64)[:, None, :] + cube
    sites = sites[sites.sum(2) % 2 == 0].reshape(len(q), 32, 3)
    w = coefficients(sites, ids, taps, seed)
    delta = (128 * (q[:, None, :] - sites)).astype(np.int64)

    def value(d):
        return (box(d, 128) * w).sum(1)

    # Queries are multiples of 1/16. Steps of 1/128 stay inside one cubic
    # on the positive side, so the forward derivative is exact even at knots.
    f = value(delta)
    grad = [(-11*f + 18*value(delta+a) - 9*value(delta+2*a) + 2*value(delta+3*a))
            * (128 / (6*pitch)) for a in np.eye(3, dtype=np.int64)]
    return np.column_stack((f, *grad))


def stencil_taps(compact):
    pitch = .68 if compact else .5/np.sqrt(2)
    xyz = lattice(1 if compact else 5)[:, ::-1]
    xyz = xyz[(xyz*xyz).sum(1) <= 32]
    r2 = (xyz*xyz).sum(1)
    if compact:
        w = .49910881686846637 * np.where(r2 == 0, 1., .72)
    else:
        w = .24172165221923209 * np.exp(-r2*pitch**2/(1 - 2*pitch**2/3))
    taps = np.column_stack((xyz, w)).astype(np.float32)
    return taps, pitch


def cases():
    rng = np.random.default_rng(1234)
    q = rng.integers(-48, 49, (64, 3)) / 16
    q[:6] = [(0,0,0), (1,1,1), (.5,.25,.25), (.25,.5,.75), (-1,.5,.5), (-1,-1,-1)]
    ids = np.arange(len(q)) % 2
    for compact, seed in [(True, 1234), (False, 5678)]:
        taps, pitch = stencil_taps(compact)
        origin = (1 - 2*ids[:, None]) * np.array([-.5, .25, -.75])
        points = np.column_stack((origin + q*pitch, ids)).astype(np.float32)
        yield taps, pitch, seed, points, reference(q, ids, taps, pitch, seed)


def main():
    release = ROOT / "build/windows-vs2022/bin/Release"
    os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(release / "python"))
    dll_directory = os.add_dll_directory(str(release))
    import falcor as f

    device = f.Device(type=f.DeviceType.D3D12)
    shader = f.ComputePass(device, string=SOURCE, cs_entry="main")
    srv = f.ResourceBindFlags.ShaderResource

    def upload(data):
        buf = device.create_structured_buffer(struct_size=16, element_count=len(data), bind_flags=srv)
        buf.from_numpy(data)
        return buf

    for taps, pitch, seed, points, expected in cases():
        out = device.create_structured_buffer(struct_size=16, element_count=len(points),
                                             bind_flags=srv | f.ResourceBindFlags.UnorderedAccess)
        args = shader.globals
        args.gFccPitch = f.float2(pitch, pitch)
        args.gFccTaps = upload(taps)
        args.gFccTapCount = len(taps)
        args.gSeed = seed
        args.gPoints = upload(points)
        args.gResults = out
        shader.execute(threads_x=len(points))
        actual = out.to_numpy().view(np.float32).reshape(-1, 4)
        err = np.abs(actual - expected)
        print(f"{len(taps)} taps, {len(points)} probes, max absolute error "
              f"value {err[:, 0].max():.3g}, gradient {err[:, 1:].max():.3g}")
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)


if __name__ == "__main__":
    main()
