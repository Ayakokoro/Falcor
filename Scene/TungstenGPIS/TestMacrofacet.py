"""D3D12 integration tests against slabs with closed-form volume transport."""
import math
from pathlib import Path
import struct
import tempfile

import numpy as np
import falcor as f


def write_slab(path, slope, ell):
    # f_mean = slope * (z-1.5), sigma = 1, 1 <= z <= 2. Use Blosc v1's
    # memcpy block format so this fixture needs no extra Python dependencies.
    with path.open("wb") as stream:
        stream.write(struct.pack("<IIf9I11fI", 0x31535047, 1, 0., 3, 3, 2, 1, 1, 1, 1, 1, 1,
                                 -1., -1., 1., 1., ell, ell, 1., 1., 1., .1, 1., 0))
        for data in (np.repeat(np.array([-.5*slope, .5*slope], dtype="<f2"), 9),
                     np.array([1.], dtype="<f4"), np.array([ell], dtype="<f4")):
            n = data.nbytes
            stream.write(struct.pack("<I4B3I", n+16, 2, 1, 2, data.itemsize, n, n, n+16))
            stream.write(data.tobytes())


def check(folder):
    scene = folder / "Slab.pyscene"
    scene.write_text("""camera = Camera()
camera.position = float3(0,0,3)
camera.target = float3(0,0,0)
camera.up = float3(0,1,0)
camera.frameWidth = 36.
camera.focalLength = 1800.
sceneBuilder.addCamera(camera)
""", encoding="utf-8")
    field = folder / "Slab.gpis"
    write_slab(field, 0., 1/math.pi)
    size = 161
    app = f.Testbed(width=size, height=size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("Slab")
    gp = graph.create_pass("Volume", "MacrofacetGPISPass", {
        "sdfFile": str(field), "sdfSunEnabled": True, "sdfSunDirection": f.float3(0,0,1),
        "sdfSunIrradiance": f.float3(4*math.pi,4*math.pi,4*math.pi), "sdfSunSkyScale": 0.,
        "sdfDirectOnly": True, "seed": 42,
    })
    graph.mark_output("Volume.color")
    graph.mark_output("Volume.coverage")
    app.render_graph = graph
    app.load_scene(scene)
    app.frame()

    def read(**props):
        gp.set_properties({"seed": 42, **props})
        hits, colors = [], []
        for _ in range(12):
            app.frame()
            hits.append(graph.get_output("Volume.coverage").to_numpy().copy().reshape(-1))
            colors.append(graph.get_output("Volume.color").to_numpy().copy().reshape(-1,4)[:,0])
        return np.stack(hits), np.stack(colors)

    # For m=0 the phase is 1/(4 pi), chi=1/(pi ell)=1. The backlit
    # return integrates exp(-2t) for a unit-thickness slab at normal incidence.
    mask, value = read()
    np.testing.assert_allclose(mask.mean(), 1.-math.exp(-1.), atol=.004)
    np.testing.assert_allclose(value.mean(), .5*(1.-math.exp(-2.)), atol=.004)
    assert np.all(value[mask == 0] == 0.) and np.all(value[mask > 0] >= math.exp(-1.)-.001)
    print("Slab coverage, direct return", mask.mean(), value.mean(), flush=True)
    no_tree, direct = read(tabulatedOctree=False, sdfDirectOnly=False, maxBounces=0)
    np.testing.assert_array_equal(mask, no_tree)
    np.testing.assert_array_equal(value, direct)
    multi_mask, multi = read(maxBounces=3, useRussianRoulette=False)
    np.testing.assert_array_equal(mask, multi_mask)
    assert np.isfinite(multi).all() and multi.mean() > value.mean()

    # Primary-albedo mode can expose ray distance without changing the event.
    # The slab is one to two units away along -Z, with a very narrow field of view.
    for distance in (True, False):
        gp.set_properties({"seed": 42, "sdfPrimaryAlbedo": True, "sdfPrimaryDistance": distance})
        app.frame()
        alpha = graph.get_output("Volume.color").to_numpy().reshape(-1, 4)[:, 3]
        hit = mask[0] > 0
        if distance:
            assert np.all(alpha[~hit] == -1.)
            assert np.all((alpha[hit] >= 1.) & (alpha[hit] <= 2.001))
        else:
            np.testing.assert_array_equal(alpha, mask[0])

    def cdf(x):
        return .5*(1.+math.erf(x/math.sqrt(2.)))

    # Reverse the mean gradient. The two directions have very different
    # extinction even though they traverse the same distribution of z.
    for slope in (1., -1.):
        write_slab(field, slope, 2.)
        u = slope*2.
        area = u*cdf(u) + math.exp(-.5*u*u)/math.sqrt(2.*math.pi)
        tau = area/u * math.log(cdf(.5*slope)/cdf(-.5*slope))
        expected = 1.-math.exp(-tau)
        hits, albedo = read(sdfFile=str(field), sdfPrimaryAlbedo=True, tabulatedOctree=True)
        np.testing.assert_array_equal(hits, albedo)
        np.testing.assert_allclose(hits.mean(), expected, atol=.004 if u > 0 else .0006)
        print("Slope, coverage, expected", slope, hits.mean(), expected, flush=True)
    print("PASS analytic extinction, phase normalization, shadow transmission, multiscattering and octree")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "build") as temp:
        check(Path(temp))
