"""Run python -B Scene/TungstenGPIS/ValidateReCacheCorners.py after a Release build.

Compare the production shared-memory kernel with direct double-precision
summation, using two neighboring tiles, sigma=1, ell=1.5 and minEll=1.
"""
import itertools
import math
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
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


def reference(p):
    result = np.zeros(4)
    ell = 1.5
    radius = 3 * ell / math.sqrt(2)
    for level, weight in enumerate((1/3, 2/3)):
        seed = hash32(SEED + 0x1cda39a1) ^ (level * 0x9e3779b9)
        h = 3 * 2**level / math.sqrt(2)
        norm = weight * math.sqrt((2/math.pi)**1.5 * (h/ell)**3 / 10)
        axes = [range(math.floor((x-radius)/h), math.floor((x+radius)/h)+1) for x in p]
        for cell in itertools.product(*axes):
            u = uniforms(cell, seed)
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


def gpu():
    release = ROOT / "build/windows-vs2022/bin/Release"
    os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
    sys.path.insert(0, str(release / "python"))
    dll_directory = os.add_dll_directory(str(release))
    import falcor as f

    # Python ShaderVar lacks indexed uniform writes. Substitute only field
    # inputs in memory, compiling all generation code from the original file.
    path = ROOT / "Source/RenderPasses/LatticeGPIS/ReCacheCorners.cs.slang"
    source = path.read_text(encoding="utf8")
    for key, value in {
        '"ReCacheCommon.slang"': '"' + path.with_name("ReCacheCommon.slang").as_posix() + '"',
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
    return corners.to_numpy().view(np.float32).reshape(2, 17, 17, 17, 4).copy()


if __name__ == "__main__":
    a = gpu()
    if not np.isfinite(a).all():
        raise RuntimeError("Non-finite ReCache corner")
    seam = np.max(np.abs(a[0, :, :, -1] - a[1, :, :, 0]))
    probes = [(0,0,0), (1,5,7), (7,7,14), (16,16,16), (15,16,12), (6,11,6), (11,16,15), (5,15,10)]
    error = max(np.max(np.abs(reference(np.array(zyx[::-1]) * .5) - a[(0,) + zyx])) for zyx in probes)
    print(f"{a.size//4} finite corners, max face difference {seam:.3g}, max CPU/GPU error {error:.3g}")
    if max(seam, error) > 1e-5:
        raise RuntimeError("ReCache corner validation exceeded 1e-5 absolute tolerance")
