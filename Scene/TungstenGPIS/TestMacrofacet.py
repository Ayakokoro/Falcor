"""D3D12 tests for macrofacet free flights on analytic slabs."""
import argparse
import math
from pathlib import Path
import struct
import tempfile

import numpy as np
import falcor as f


def write_slab(path, means, ell, sigmas=(1.,), rear_ell=None):
    # Unit cells, starting at z=2 and moving towards -Z. The file stores
    # increasing z. Each of these small grids fits in one Blosc memcpy block.
    assert 2 <= len(means) <= 8 and len(sigmas) in (1, len(means))
    with path.open("wb") as stream:
        slabs = [(3.-len(means), ell)]
        if rear_ell is not None:
            # One unit of vacuum between the slabs. Store the rear slab
            # first so that ray order differs from the buffer layout.
            slabs.insert(0, (3.-2*len(means), rear_ell))
        stream.write(struct.pack("<IIf", 0x31535047, len(slabs), 0.))
        for z, length in slabs:
            stream.write(struct.pack("<9I11fI", 3, 3, len(means), 1, 1, len(sigmas), 1, 1, 1,
                                     -1., -1., z, 1., length, length, 1., 1., 1., .1, 1., 0))
            for data in (np.repeat(np.array(means[::-1], dtype="<f2"), 9),
                         np.array(sigmas[::-1], dtype="<f4"), np.array([length], dtype="<f4")):
                n = data.nbytes
                stream.write(struct.pack("<I4B3I", n+16, 2, 1, 2, data.itemsize, n, n, n+16))
                stream.write(data.tobytes())


def slab_cdf(means, ell, depth):
    """First collision by the given depth from entry, at normal incidence.

    The mean is piecewise linear. Sigma is one, or arbitrary when the mean
    vanishes everywhere (the normalized mean and its gradient then vanish).
    """
    def cdf(x):
        return .5*math.erfc(-x/math.sqrt(2.))

    def pdf(x):
        return math.exp(-.5*x*x)/math.sqrt(2.*math.pi)

    tau = 0.
    for i, (a, b) in enumerate(zip(means, means[1:])):
        fraction = min(1., depth-i)
        if fraction <= 0.:
            break
        u = (a-b)*ell
        if u == 0.:
            tau += fraction*pdf(a)/cdf(a)*pdf(0.)/ell
        else:
            area = u*cdf(u) + pdf(u)
            tau += area/u * math.log(cdf(a)/cdf(a + fraction*(b-a)))
    return -math.expm1(-tau)


def check(folder, fixed_only=False):
    modes = ("fixed",) if fixed_only else ("integral", "delta", "fixed")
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
    write_slab(field, (0., 0.), 1/math.pi)
    size = 161
    app = f.Testbed(width=size, height=size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("Slab")
    gp = graph.create_pass("Volume", "MacrofacetGPISPass", {
        "sdfFile": str(field), "sdfSunEnabled": True, "sdfSunDirection": f.float3(0,0,1),
        "sdfSunIrradiance": f.float3(4*math.pi,4*math.pi,4*math.pi), "sdfSunSkyScale": 0.,
        "sdfDirectOnly": True, "seed": 42, **({"tracking": "fixed"} if fixed_only else {}),
    })
    graph.mark_output("Volume.color")
    graph.mark_output("Volume.coverage")
    app.render_graph = graph
    app.load_scene(scene)
    app.frame()

    def read(**props):
        gp.set_properties({"seed": 42, **props})
        hits, colors, alpha = [], [], []
        for _ in range(12):
            app.frame()
            hits.append(graph.get_output("Volume.coverage").to_numpy().copy().reshape(-1))
            rgba = graph.get_output("Volume.color").to_numpy().copy().reshape(-1, 4)
            colors.append(rgba[:, 0])
            alpha.append(rgba[:, 3])
        return np.stack(hits), np.stack(colors), np.stack(alpha)

    assert gp.properties["tracking"] == modes[0]
    for mode in modes:
        # With m=0, the conductor phase is 1/(4 pi), chi=1/(pi ell)=1.
        # The direct return integrates exp(-2t) over the unit slab. Ratio
        # tracking can return zero even though the primary collision was real.
        mask, value, _ = read(tracking=mode, tabulatedOctree=True, sdfDirectOnly=True, sdfPrimaryAlbedo=False)
        assert gp.properties["tracking"] == mode
        np.testing.assert_allclose(mask.mean(), 1.-math.exp(-1.), atol=.004)
        np.testing.assert_allclose(value.mean(), .5*(1.-math.exp(-2.)), atol=.004)
        assert np.all(value[mask == 0] == 0.) and np.all(value >= 0.)
        if mode == "integral":
            assert np.all(value[mask > 0] >= math.exp(-1.)-.001)
        elif mode == "fixed":
            # This scene's unit response makes binary shadow tests observable.
            assert np.any((mask > 0) & (value == 0.))
            np.testing.assert_allclose(value[value > 0], 1., atol=2.e-6)
        else:
            # A silent fallback to integration everywhere would also pass
            # the mean tests, but would never yield these low shadow weights.
            assert np.any(value[mask > 0] < math.exp(-1.)-.001)
        print(mode, "slab coverage, direct return", mask.mean(), value.mean(), flush=True)
        no_tree, direct, _ = read(tabulatedOctree=False, sdfDirectOnly=False, maxBounces=0)
        if mode == "integral":
            np.testing.assert_array_equal(mask, no_tree)
            np.testing.assert_array_equal(value, direct)
        else:
            np.testing.assert_allclose(no_tree.mean(), 1.-math.exp(-1.), atol=.004)
            np.testing.assert_allclose(direct.mean(), .5*(1.-math.exp(-2.)), atol=.004)
        multi_mask, multi, _ = read(maxBounces=3, useRussianRoulette=False)
        np.testing.assert_array_equal(no_tree, multi_mask)
        assert np.isfinite(multi).all() and multi.mean() > direct.mean()
        primary, albedo, alpha = read(sdfPrimaryAlbedo=True, sdfPrimaryDistance=False)
        np.testing.assert_array_equal(primary, no_tree)
        np.testing.assert_array_equal(albedo, primary)
        np.testing.assert_array_equal(alpha, primary)

    # Exercise nonconstant hazards and null collisions. A wide band keeps
    # the near-vacuum fixture (mean=4) from being intentionally culled.
    for name, means, sigmas, ell, depths in (
        ("uniform", (0., 0.), (1.,), 1/math.pi, (.25, .5, .75)),
        ("forward", (.5, -.5), (1.,), 2., (.25, .5, .75)),
        ("reverse", (-.5, .5), (1.,), 2., (.25, .5, .75)),
        ("varying slopes", (.5, -.5, -.5, .5), (1.,), 2., (.5, 1.5, 2.5)),
        ("varying amplitude", (0., 0., 0.), (.5, 1., 2.), 1/math.pi, (.5, 1.5)),
        # The partial brick is encountered first. Carry the exponential
        # threshold into the next brick, including across fallback regions.
        ("two bricks", (1., .75, .5, .25, 0., -.25, -.5, -.75), (1.,), 2., (1.5, 3., 4.5, 6.)),
        ("integral to delta", (0.,)*7, (0., 1., 1., 1., 1., 1., 1.), 1., (1., 2., 4.)),
        ("delta to integral", (0.,)*7, (1., 1., 1., 1., 1., 1., 0.), 1., (1., 2., 4.)),
        ("thin transition", (16., -16.), (1.,), .1, (.4375, .5, .5625)),
        ("near vacuum", (4., 4.), (1.,), 1/math.pi, (.5,)),
    ):
        write_slab(field, means, ell, sigmas)
        for mode in modes:
            if mode == "fixed" and min(sigmas) <= 0:
                continue
            hits, albedo, distances = read(sdfFile=str(field), tracking=mode, sdfPrimaryAlbedo=True,
                                           sdfPrimaryDistance=True, tabulatedOctree=True, tabulatedOctreeSigma=6.)
            np.testing.assert_array_equal(hits, albedo)
            assert np.all(distances[hits == 0.] == -1.)
            hit_t = distances[hits > 0.]
            assert np.all((hit_t >= 1.) & (hit_t <= len(means)+.001))
            for d in (*depths, len(means)-1):
                expected = slab_cdf(means, ell, d)
                # The sensor has a small but finite field of view. Count all
                # in-bounds hits at the slab exit, including oblique rays.
                actual = hits.mean() if d == len(means)-1 else np.count_nonzero(hit_t <= 1.+d)/hits.size
                tol = min(.004, 5*math.sqrt(expected*(1.-expected)/hits.size) + .00002)
                np.testing.assert_allclose(actual, expected, atol=tol, err_msg=f"{mode} {name} at depth {d}")
            print(mode, name, "coverage, expected", hits.mean(), expected, flush=True)
    # At the front z >= 100 or z >= 5, but an unbounded tangent predicts
    # z = 0. The rear cell keeps their common octree leaf active. The 5
    # sigma fixture also exercises slope limiting inside the cutoff.
    for middle, tol in ((.01, 0.), (.2, 3.e-5)):
        write_slab(field, (1., 1., 0.), 1., sigmas=(0., middle, 1.))
        for mode in modes:
            if mode == "fixed":
                try:
                    gp.set_properties(dict(sdfFile=str(field), tracking=mode))
                except f.RuntimeError as exc:
                    assert "requires sigma" in str(exc)
                else:
                    raise AssertionError("Fixed tracking accepted a zero-amplitude input")
                continue
            hits, _, depth = read(sdfFile=str(field), tracking=mode, sdfPrimaryAlbedo=True, sdfPrimaryDistance=True)
            assert hits.any() and ((hits > 0) & (depth < 2.-1.e-5)).mean() <= tol
    write_slab(field, (0., 0.), 1/math.pi, rear_ell=4/math.pi)
    for mode in modes:
        hits, _, depth = read(sdfFile=str(field), tracking=mode, sdfPrimaryAlbedo=True, sdfPrimaryDistance=True)
        np.testing.assert_allclose(hits.mean(), 1.-math.exp(-1.25), atol=.004)
        np.testing.assert_allclose((depth >= 3.).mean(), math.exp(-1.)-math.exp(-1.25), atol=.004)
        assert not np.any((depth > 2.001) & (depth < 3.))
    print("PASS", modes, "coverage/CDF, shadows, multiscattering, octree and two objects")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "build") as temp:
        check(Path(temp), args.fixed_only)
