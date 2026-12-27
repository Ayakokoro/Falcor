"""Run python -B Scene/TungstenGPIS/ValidateReCacheCorners.py after a Release build.

Compare cached corners and direct 3D queries with double-precision summation.
Check tile seams, query order and realization seed replay.
"""
import itertools
import math
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SHADERS = ROOT / "Source/RenderPasses/LatticeGPIS"
SEED = 1234
MASK = 0xffffffff


def hash32(x):
    x = ((x ^ (x >> 16)) * 0x7feb352d) & MASK
    x = ((x ^ (x >> 15)) * 0x846ca68b) & MASK
    return x ^ (x >> 16)


def uniforms(cell, level_seed):
    # Evaluate the cell's entire PCG stream sequentially, without GPU jump-ahead.
    x, y, z = ((c + 1) & MASK for c in cell)
    morton = sum(((coord >> i) & 1) << (3*i + j)
                 for i in range(10) for j, coord in enumerate((z, y, x)))
    high = (x >> 10) ^ ((y >> 10) * 0x9e3779b9) ^ ((z >> 10) * 0x7f4a7c15)
    state = ((morton + level_seed) & MASK) ^ hash32(high & MASK)
    while True:
        v = (((state >> 18) ^ state) >> 27) & MASK
        r = state >> 59
        yield ((((v >> r) | (v << ((32-r) & 31))) & MASK) >> 9) / 2**23
        state = (state * 6364136223846793005 + 1) & 0xffffffffffffffff


def reference(p, sigma, ell, ell_min, object_id, seed):
    result = np.zeros(4)
    if sigma <= 0:
        return result
    ell = max(ell, ell_min)
    radius = 3 * ell / math.sqrt(2)
    first = math.floor(math.log2(ell / ell_min))
    a = ell / (ell_min * 2**first) - 1
    if a < 1e-3 or a > 1 - 1e-3:
        a = round(a)
    base = hash32((seed + object_id * 0x85ebca6b + 0x1cda39a1) & MASK)
    for level, weight in enumerate(((1-a)/(1+a), 2*a/(1+a)), start=first):
        if weight == 0:
            continue
        level_seed = base ^ ((level * 0x9e3779b9) & MASK)
        h = 3 * ell_min * 2**level / math.sqrt(2)
        norm = sigma * weight * math.sqrt((2/math.pi)**1.5 * (h/ell)**3 / 10)
        axes = [range(math.floor((x-radius)/h), math.floor((x+radius)/h)+1) for x in p]
        for cell in itertools.product(*axes):
            u = uniforms(cell, level_seed)
            for _ in range(10):
                z, y, x = next(u), next(u), next(u)
                d = (np.array(cell) + (x, y, z)) * h - p
                phi = math.tau * next(u)
                amplitude = math.sqrt(-2 * math.log(1-next(u))) * math.cos(phi)
                if d @ d < radius**2:
                    value = amplitude * norm * math.exp(-(d @ d) / ell**2)
                    result[0] += value
                    result[1:] += d * (2 * value / ell**2)
    return result


def make_queries(corners):
    # Each row holds offset.xyz, sigma, ell, ellMin, objectID and padding.
    rng = np.random.default_rng(SEED)
    queries = np.zeros((len(corners) + 32, 8), dtype=np.float32)
    queries[:len(corners), :3] = np.asarray(corners)[:, ::-1] * .5
    queries[:len(corners), 3:6] = (1., 1.5, 1.)
    q = queries[len(corners):]
    q[:, :3] = rng.uniform(-2., 8., size=(len(q), 3))
    q[:, 3] = rng.uniform(.2, 1., size=len(q))
    q[:, 5] = rng.choice([.5, 1., 1.5], size=len(q))
    q[:, 6] = np.arange(len(q)) % 2
    ratios = rng.uniform(1., 6., size=len(q))
    # Cover the minimum length clamp, both blend cutoffs and octave changes.
    ratios[:6] = (.75, 1., 1.0005, 1.9995, 2., 4.)
    q[:, 4] = q[:, 5] * ratios
    q[-1, 3] = 0.
    return queries


def gpu(queries):
    release = ROOT / "build/windows-vs2022/bin/Release"
    os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(release / "python"))
    dll_directory = os.add_dll_directory(str(release))
    import falcor as f

    # Python ShaderVar lacks indexed uniform writes. Substitute only field
    # inputs in memory, compiling all generation code from the original file.
    path = SHADERS / "ReCacheCorners.cs.slang"
    source = path.read_text(encoding="utf8")
    for key, value in {
        '"ReCacheCommon.slang"': '"' + path.with_name("ReCacheCommon.slang").as_posix() + '"',
        '"ReCacheConvolution.slang"': '"' + path.with_name("ReCacheConvolution.slang").as_posix() + '"',
        "gField.clipLevels[id].xyz": "float3(0.f)",
        "gField.objectParams[id].x": "1.f",
        "rcParameters(objectOrigin + offset, id)": "float2(1.f, 1.5f)",
    }.items():
        if source.count(key) != 1:
            raise RuntimeError(f"Check ReCache corner fixture binding for {key}")
        source = source.replace(key, value)
    device = f.Device(type=f.DeviceType.D3D12)
    shader = f.ComputePass(device, string=source, cs_entry="main")
    srv = f.ResourceBindFlags.ShaderResource

    def upload(data):
        buffer = device.create_structured_buffer(struct_size=data.strides[0], element_count=len(data), bind_flags=srv)
        buffer.from_numpy(data)
        return buffer

    count = 17**3
    tiles = np.zeros((2, 8), dtype=np.uint32)
    tiles.view(np.float32)[1, 0] = 8.
    tiles[:, 4] = 16
    tiles[1, 6] = count
    chunks = np.array([(i, j) for i in range(2) for j in range(0, count, 256)], dtype=np.uint32)
    corners = device.create_structured_buffer(struct_size=16, element_count=2*count,
                                              bind_flags=srv | f.ResourceBindFlags.UnorderedAccess)
    args = shader.globals
    args.gWidths = f.float2(8., 8.)
    args.gSeed = SEED
    args.gTiles = upload(tiles)
    args.gChunks = upload(chunks)
    args.gCorners = corners
    args.gChunkCount = args.gRowWidth = len(chunks)
    shader.execute(threads_x=256 * len(chunks))
    cached = corners.to_numpy().view(np.float32).reshape(2, 17, 17, 17, 4).copy()

    source = f'''#include "{SHADERS.as_posix()}/GPISCameraRay.slang"
#include "{SHADERS.as_posix()}/ReCacheConvolution.slang"
struct Probe {{ float4 offsetSigma, params; }};
StructuredBuffer<Probe> gProbes;
RWStructuredBuffer<float4> gResults;
uniform uint gCount, gSeed;
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{{
    if (tid.x >= gCount) return;
    Probe p = gProbes[tid.x];
    gResults[tid.x] = rcDirectNoise(p.offsetSigma.xyz, p.offsetSigma.w, p.params.x,
                                     p.params.y, uint(p.params.z), gSeed);
}}
'''
    direct = f.ComputePass(device, string=source, cs_entry="main")
    results = device.create_structured_buffer(struct_size=16, element_count=len(queries),
                                              bind_flags=srv | f.ResourceBindFlags.UnorderedAccess)
    direct.globals.gResults = results
    direct.globals.gCount = len(queries)

    def evaluate(points, seed):
        direct.globals.gProbes = upload(points)
        direct.globals.gSeed = seed
        direct.execute(threads_x=len(points))
        return results.to_numpy().view(np.float32).reshape(-1, 4).copy()

    values = evaluate(queries, SEED)
    changed = evaluate(queries, SEED + 1)
    order = np.random.default_rng(SEED).permutation(len(queries))
    replay = evaluate(queries[order], SEED)
    if not np.array_equal(replay, values[order]):
        raise RuntimeError("Direct 3D results changed after replaying the seed in shuffled query order")
    if np.array_equal(values, changed):
        raise RuntimeError("Direct 3D results did not change for a new realization seed")
    return cached, values, changed


if __name__ == "__main__":
    probes = [(0,0,0), (1,5,7), (7,7,14), (16,16,16), (15,16,12), (6,11,6), (11,16,15), (5,15,10)]
    queries = make_queries(probes)
    a, values, changed = gpu(queries)
    if not np.isfinite(a).all():
        raise RuntimeError("Non-finite ReCache corner")
    seam = np.max(np.abs(a[0, :, :, -1] - a[1, :, :, 0]))
    cached = np.array([a[(0,) + zyx] for zyx in probes])
    for seed, actual in ((SEED, values), (SEED + 1, changed)):
        expected = np.array([reference(q[:3], *q[3:6], int(q[6]), seed) for q in queries.astype(float)])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
        print(f"{len(queries)} direct queries, seed {seed}, max CPU/GPU error {np.max(np.abs(actual-expected)):.3g}")
        if seed == SEED:
            error = np.max(np.abs(cached - expected[:len(probes)]))
            np.testing.assert_allclose(cached, values[:len(probes)], rtol=0, atol=1e-5)
    print(f"{a.size//4} finite corners, max face difference {seam:.3g}, max CPU/GPU error {error:.3g}")
    if max(seam, error) > 1e-5:
        raise RuntimeError("ReCache corner validation exceeded 1e-5 absolute tolerance")
