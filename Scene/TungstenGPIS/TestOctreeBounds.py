"""D3D12 readback tests for the real GPIS octree bounds builder.

Compare every field of the packed child/parent buffers with an independent
NumPy reduction. Exercise sparse offsets, broadcast axes and partial tiles.
"""
from pathlib import Path

import falcor as f
import numpy as np


SHADER = Path(__file__).resolve().parents[2] / "Source/RenderPasses/LatticeGPIS/BuildOctreeBounds.cs.slang"


def reference(block, voxel, spacing, radius):
    low = block.min(axis=(0, 1, 2))
    high = block.max(axis=(0, 1, 2))
    diffs = [np.abs(np.diff(block, axis=i)).max(axis=(0, 1, 2)) for i in range(3)]
    dm, ds, dl = np.linalg.norm(diffs, axis=0) / voxel
    s = spacing / low[2]
    taper = min(.5, .5*radius)
    window = .894 * 1.5/taper * np.exp(-(radius-taper)**2) * np.sqrt(2*(taper+s))
    w = np.sqrt(1 + .799*s)
    x = np.sqrt(1 + 1.175*s) + window
    l = np.sqrt(.5 + .725*s) + radius*window
    return np.array([low[0], high[0], high[1], dm*1.0001, (ds*w + high[1]/low[2]*(x+dl*l))*1.0001])


def build(device, grids, voxel, spacing, radius, active):
    srv = f.ResourceBindFlags.ShaderResource
    flags = srv | f.ResourceBindFlags.UnorderedAccess
    cells = np.array(grids[0].shape[::-1]) - 1
    dims = (cells + 15) // 16
    count = int(np.prod(dims))
    # Reverse the order of the sparse children so that relying on dense indexing fails.
    child_map = np.full(count, 0xffffffff, dtype=np.uint32)
    child_map[active] = count + 8 * np.arange(len(active))
    index = device.create_structured_buffer(4, count, bind_flags=srv)
    index.from_numpy(child_map)
    bounds = device.create_structured_buffer(20, count + len(active)*8, bind_flags=flags)
    program = f.ComputePass(device, file=SHADER, cs_entry="main")
    v = program.globals
    textures = []
    for a, name in zip(grids, ("gMean", "gSigma", "gEll")):
        fmt = f.ResourceFormat.R16Float if a.dtype == np.float16 else f.ResourceFormat.R32Float
        tex = device.create_texture(*a.shape[::-1], format=fmt, mip_levels=1, bind_flags=srv)
        tex.from_numpy(np.ascontiguousarray(a))
        textures.append(tex)
        v[name] = tex
        if name != "gMean":
            v[name+"Mask"] = f.int4(*(-int(n > 1) for n in a.shape[::-1]), 0)
    v.gCells = f.uint3(*map(int, cells))
    v.gTiles = f.uint4(*map(int, dims), 0)
    v.gVoxel = voxel
    v.gSpacing = spacing
    v.gRadius = radius
    v.gChildMap = index
    v.gBounds = bounds
    v.gCount = count
    v.gRowWidth = 5
    program.execute(5*256, (count+4)//5, 8)
    reduce = f.ComputePass(device, file=SHADER, cs_entry="reduceParents")
    reduce.globals.gCount = count
    reduce.globals.gRowWidth = 128
    reduce.globals.gChildMap = index
    reduce.globals.gBounds = bounds
    reduce.execute(count)
    actual = bounds.to_numpy().view(np.float32).reshape(-1, 5)
    assert np.isfinite(actual).all()
    # np.pad matches the repeated final corner on each partial boundary.
    full = np.stack(np.broadcast_arrays(*grids), axis=-1).astype(np.float64)
    full = np.pad(full, [(0, int(n)) for n in (16*dims-cells)[::-1]] + [(0,0)], mode="edge")
    expected = np.zeros_like(actual)
    for i in range(count):
        origin = np.array(np.unravel_index(i, dims[::-1]))*16
        def region(p, side):
            return reference(full[tuple(slice(x, x+side+1) for x in p)], voxel, spacing, radius)
        if i not in active:
            expected[i] = region(origin, 16)
            continue
        base = int(child_map[i])
        for j in range(8):
            offset = 8*np.array(np.unravel_index(j, (2,2,2)))
            expected[base+j] = region(origin+offset, 8)
        expected[i] = expected[base:base+8].max(axis=0)
        expected[i, 0] = expected[base:base+8, 0].min()
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-7)
    print("PASS", len(actual), "GPU node bounds", "radius", radius, "spacing", spacing)


def check_clipmap(device, rng):
    # Two atlas levels. Fine origin and ring offsets deliberately disagree
    # on every axis. Boundary values come from the shifted parent window.
    n, dim = 17, 3
    data = rng.uniform(.04, .65, (2, n, n, n, 4)).astype(np.float32)
    data[0, ..., 0] -= 1.
    data[1, ..., 0] += 3.
    origins = ((6, 4, 2), (0, 0, 0))  # arrays use Z, Y, X
    offsets = ((4, 13, 5), (7, 8, 3))
    atlas = np.concatenate([np.roll(a, s, axis=(0, 1, 2)) for a, s in zip(data, offsets)])
    srv = f.ResourceBindFlags.ShaderResource
    tex = device.create_texture(n, n, n*2, format=f.ResourceFormat.RGBA32Float, mip_levels=1, bind_flags=srv)
    tex.from_numpy(np.ascontiguousarray(atlas))
    bounds = device.create_structured_buffer(20, 2*dim**3, bind_flags=srv | f.ResourceBindFlags.UnorderedAccess)
    bounds.from_numpy(np.zeros((2*dim**3, 5), dtype=np.float32))
    # Python ShaderVar only accepts named members. Supply the three uniform
    # arrays as buffers for this fixture. All indexing, transition logic and
    # reductions stay identical. TestClipmapBounds.py tests the runtime bindings.
    field_source = SHADER.with_name("SdfField.slang").read_text(encoding="utf8")
    for ty, name in (("int4", "clipOffsets"), ("int4", "octreeClipOrigins"), ("float4", "clipLevels")):
        assert f"{ty} {name}[12];" in field_source
        field_source = field_source.replace(f"{ty} {name}[12];", f"StructuredBuffer<{ty}> {name};")
    source = SHADER.read_text(encoding="utf8").replace('#include "SdfField.slang"', field_source)
    desc = f.ProgramDesc()
    desc.add_shader_module().add_string(source, SHADER)
    desc.cs_entry("main")
    program = f.ComputePass(device, desc=desc,
                            defines={"GPIS_MESH_CLIPMAP": "1", "GPIS_UNIFIED_FIELD": "1", "GPIS_CLIP_BOUNDS": "1"})
    v = program.globals
    v.gBounds = bounds
    v.gSpacing = .02
    v.gRadius = 3.
    field = v.gField
    field.clipValues = tex
    field.clipCount = 2
    field.clipFirstLevel = 0
    field.clipResolution = n
    def array(rows, dtype):
        buf = device.create_structured_buffer(16, 2, bind_flags=srv)
        buf.from_numpy(np.asarray(rows, dtype=dtype))
        return buf
    field.clipOffsets = array([(*a[::-1], 0) for a in offsets], np.int32)
    field.octreeClipOrigins = array([(*a[::-1], 0) for a in origins], np.int32)
    field.clipLevels = array([(.5, 1., 1.5, .25), (0., 0., 0., .5)], np.float32)
    for i in (1, 0):
        v.gLevel = i
        v.gVoxel = .25 * (1 << i)
        program.execute(dim*256, dim, dim)
    actual = bounds.to_numpy().view(np.float32).reshape(-1, 5)
    expected = np.zeros_like(actual)
    full = data[..., :3].astype(np.float64)
    for p in np.ndindex(n, n, n):
        if min(p) == 0 or max(p) == n-1:
            q = np.array(origins[0]) + p
            # Parent coordinates are q/2. Take the average over all adjacent
            # parents on the half-axes, including the four-corner face case.
            box = tuple(slice(k//2, (k+1)//2+1) for k in q)
            full[0][p] = full[1][box].mean(axis=(0, 1, 2))
    for i, origin in enumerate(origins):
        for j, p in enumerate(np.ndindex(dim, dim, dim)):
            start = 8*np.array(p) - np.array(origin)%8
            if (start >= n-1).any():
                continue  # extra slots of the aligned parent stay untouched
            box = tuple(slice(max(k, 0), min(k+9, n)) for k in start)
            expected[i*dim**3 + j] = reference(full[i][box], .25*(1 << i), .02, 3.)
    np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=1e-6)
    print("PASS 35 active clip nodes, toroidal atlas offsets, clipped edges, parent transition and unused slots")


def check_derivative():
    # Directly differentiate lattice tap vectors in normalized units at many phases.
    for s, radius in ((.05, 3.), (.5, 3.), (.75, .9), (.375, 1.7), (1.25, 4.)):
        taper = min(.5, radius/2)
        k = int(np.ceil(radius/s)) + 1
        x = s * (np.arange(-k,k+1)[None,:] + np.linspace(0,1,97)[:,None])
        v = np.clip((radius-np.abs(x))/taper, 0., 1.)
        win = v*v*(3.-2.*v)
        gaussian = .893243842 * np.sqrt(s) * np.exp(-x*x)
        w = gaussian*win
        wx = gaussian*(-2*x*win - np.sign(x)*6*v*(1-v)/taper)
        wl = -.5*w - x*wx
        for ds, dl in ((0.,0.), (1.1,-.5), (-.3,1.7)):
            g = np.indices((2,2,2))[0]
            block = np.stack([g*0, 2-g*abs(ds), 1+g*abs(dl)], axis=-1)
            limit = reference(block, 1., s, radius)[4]
            assert np.linalg.norm(ds*w + 2*(wx+dl*wl), axis=1).max() < limit
    print("PASS derivative of the discrete tapered kernel, 97 phases, 5 spacing/radius pairs")


if __name__ == "__main__":
    check_derivative()
    rng = np.random.default_rng(329)
    device = f.Device(type=f.DeviceType.D3D12)
    shape = (19, 23, 36)
    mu = rng.normal(size=shape).astype(np.float16)
    mu[:, :, :9] = -np.abs(mu[:, :, :9])
    mu[:, :, 25:] = np.abs(mu[:, :, 25:])
    for radius, spacing, broadcast in ((3., .0158, True), (1.3, .012, False)):
        sigma = rng.uniform(0, .35, (1,shape[1],1) if broadcast else shape).astype(np.float32)
        ell = rng.uniform(.03, .21, (1,1,shape[2]) if broadcast else shape).astype(np.float32)
        build(device, (mu, sigma, ell), .00125, spacing, radius, [11, 8, 5, 2, 0])
    check_clipmap(device, rng)
