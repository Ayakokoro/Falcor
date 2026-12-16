"""D3D12 regression tests for single-cell GPIS traversal and adaptive intervals.

Run alongside TestMacrofacet.py. No external scene assets are needed.
"""
from pathlib import Path
import struct
import tempfile

import falcor as f
import numpy as np

from TestMacrofacet import write_slab


def write_thin_layer(path, sign):
    # A 37-cell march has a thin excursion of the opposite sign in the
    # middle. Looking at just a node's endpoints would miss both roots.
    nz = 38
    z, y, x = np.indices((nz, 3, 3))
    mu = np.where(z == 18, -3.5, 2.) + .01*(x+y)
    grids = ((sign*mu).astype("<f2"), (.85+.001*y).astype("<f4"), (64+.03*z+.02*x).astype("<f4"))
    with path.open("wb") as stream:
        stream.write(struct.pack("<IIf", 0x31535047, 1, 0.))
        stream.write(struct.pack("<9I11fI", *((3, 3, nz)*3), -1., -1., 3.-nz, 1., 64., 66., 1., 1., 1., .1, 1., 0))
        for grid in grids:
            for j in range(0, nz, 8):
                buf = grid[j:j+8].tobytes()
                n = len(buf)
                stream.write(struct.pack("<I4B3I", n+16, 2, 1, 2, grid.itemsize, n, n, n+16))
                stream.write(buf)


def check(folder):
    scene = folder / "Test.pyscene"
    scene.write_text("""cam = Camera()
cam.position = float3(0,0,3)
cam.target = float3(0,0,0)
cam.up = float3(0,1,0)
cam.frameWidth = 36.
cam.focalLength = 1800.
sceneBuilder.addCamera(cam)
""", encoding="utf-8")
    w, h = 81, 77  # include partial thread groups
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(scene)
    path = folder / "slab.gpis"
    # 2 x 2 x 7 cells. The only ambiguous cell lies in a partial octree brick.
    profile = (8., 8., 8., -8., -8., -8., -8., -8.)
    write_slab(path, profile, .125, sigmas=(0.,))
    graph = app.create_render_graph("TestAdaptive")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", dict(sdfFile=str(path), sdfPrimaryNormals=True))
    assert gp.properties["tabulatedOctreeLeafSize"] == 1 and gp.properties["tabulatedOctreeSigma"] == 3.
    assert gp.properties["latticeAdaptiveSteps"] == 0
    assert gp.properties["latticeNodeSigma"] == 0.
    graph.mark_output("GPIS.color")
    graph.mark_output("GPIS.traversalStats")
    graph.mark_output("GPIS.nodeStats")
    app.render_graph = graph
    app.frame()

    def read(steps=0, leaf=1, band=3., seed=789, **props):
        gp.set_properties(dict(seed=seed, tabulatedOctree=bool(leaf), tabulatedOctreeLeafSize=leaf or 1,
                               tabulatedOctreeSigma=band, latticeAdaptiveSteps=steps, **props))
        app.frame()
        image = graph.get_output("GPIS.color").to_numpy().copy().reshape(-1, 4)
        counts = graph.get_output("GPIS.traversalStats").to_numpy().copy().reshape(-1, 4)
        assert np.isfinite(image).all() and counts.dtype == np.uint32
        if steps < 4:
            assert not counts[:, 3].any()
        if steps == 0:
            assert not counts[:, 2].any()
        return image, counts.sum(axis=0, dtype=np.uint64)

    def node_stats():
        return graph.get_output("GPIS.nodeStats").to_numpy().reshape(-1, 4).sum(axis=0, dtype=np.uint64)

    for sign in (1, -1):
        write_slab(path, tuple(sign * v for v in profile), .125, sigmas=(0.,))
        ref, full = read(leaf=0, sdfFile=str(path))
        assert np.all((ref[:, 3] >= 3.499) & (ref[:, 3] < 3.502))
        for leaf in (1, 4, 1):
            color, counts = read(steps=4, leaf=leaf)
            np.testing.assert_array_equal(ref, color)
            # The view starts at z index 7. The partial 4^3 brick contains
            # cells 6, 5 and 4, of which only cell 4 contains the root.
            assert counts[0] == (1 if leaf == 1 else 3) * w*h and counts[0] <= full[0], (sign, leaf, counts, full)
            assert counts[2] == counts[3] == 0

    # Variable sigma, both signs, two fields with different noise lattices.
    write_slab(path, (5., 4., 2.2, 1.2, .7, .3, .8), .13, sigmas=(.6, .85, 1.2, 1., .8, .6, .7), rear_ell=.09)
    read(sdfFile=str(path))
    original = None
    for band, spacing in ((3., .5), (6., .375), (1.5, .5), (3., .5)):
        ref, base = read(band=band, latticeSpacingInEll=spacing)
        assert np.any(ref[:, 3] > 0)
        for steps in (2, 4):
            image, counts = read(steps=steps, band=band)
            assert counts[2 if steps == 2 else 3] > 0 and counts[1] < base[1]
            # This fixture checks one fixed realization, not a global error bound.
            np.testing.assert_array_equal(ref, image)
        if band == 3.:
            if original is not None:
                np.testing.assert_array_equal(original, ref)
            original = ref

    # A real jump with a sharply varying mean, nonconstant width/amplitude,
    # two sign orientations, partial tiles, multiple octree and kernel settings.
    for sign in (1, -1):
        write_thin_layer(path, sign)
        read(sdfFile=str(path), latticeNodeSigma=0.)
        for leaf, band, step, radius in ((1, 3., .5, 3.), (4, 3., .5, 3.), (1, 4., .4, 2.5), (1, 3., .5, 3.)):
            ref, base = read(leaf=leaf, band=band, latticeNodeSigma=0., latticeSpacingInEll=step, kernelRadiusInEll=radius)
            assert not node_stats().any()
            assert (ref[:, 3] > 0).mean() > .95
            image, counts = read(leaf=leaf, band=band, latticeNodeSigma=6.)
            tests, jumps, planes, conditioned = node_stats()
            assert tests >= jumps > 0 and planes > jumps and conditioned == 0
            assert counts[0] < base[0] and counts[1] < base[1]
            np.testing.assert_array_equal(image[:, 3] >= 0, ref[:, 3] >= 0)
            np.testing.assert_allclose(image, ref, atol=1e-5, rtol=1e-6)
        read(leaf=0, latticeNodeSigma=6.)
        assert not node_stats().any()
    print("PASS cross-voxel jumps, thin layer, both orientations, sparse bounds refresh and no-octree fallback")

    # An opt-in request must not change the dedicated knot cache or two-level kernels.
    write_slab(path, (5., 4., 2.2, 1.2, .7, .3, .8), .13, sigmas=(.6, .85, 1.2, 1., .8, .6, .7), rear_ell=.09)
    read(sdfFile=str(path), latticeNodeSigma=0.)
    graph.unmark_output("GPIS.traversalStats")
    graph.unmark_output("GPIS.nodeStats")
    for mode, cache in ((0, 1), (0, 2), (1, 0), (2, 0)):
        pair = []
        for steps in (0, 4):
            gp.set_properties(dict(seed=749, latticeMode=mode, latticeKnotSubdivisions=cache, latticeAdaptiveSteps=steps,
                                   latticeNodeSigma=6. if steps else 0.))
            app.frame()
            pair.append(graph.get_output("GPIS.color").to_numpy().copy())
        np.testing.assert_array_equal(*pair)
    print("PASS positive/negative traversal, partial bricks, variable amplitude, two objects, cache and two-level fallback")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / "build") as temp:
        check(Path(temp))
