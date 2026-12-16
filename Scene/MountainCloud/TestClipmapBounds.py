"""Test the shared GPIS octree on moving and partially published clipmaps.

Use the Release Python module with a D3D12 device. Only the small
Ridge and CloudBand assets checked into this directory are required.
"""
from pathlib import Path

import falcor as f
import numpy as np


SCENE = Path(__file__).resolve().parent


def check():
    app = f.Testbed(width=111, height=63, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE / "Sunrise.pyscene")
    camera = app.scene.camera
    camera.aspectRatio = 111 / 63
    camera.position = f.float3(.16, 1.95, 2.21)
    camera.target = f.float3(0, .85, 0)
    graph = app.create_render_graph("TestClipmapBounds")
    # Long correlations relative to the finest cell expose more opportunities
    # for cross-cell jumps than the default short-scale cloud preset.
    gp = graph.create_pass("GPIS", "LatticeGPISPass", dict(
        kernelMode="spatial", meshFile=str(SCENE / "Ridge.obj"), cloudDensityFile=str(SCENE / "CloudBand.vdb"),
        cloudEnabled=True, cloudDensityGrid="density", fieldBandSigma=3., fieldBlendWidth=.04,
        cloudAmplitude=.095, cloudExtinctionScale=1., amplitude=.065, correlationLength=1.25, cloudCorrelationLength=1.15,
        clipmapResolution=33, clipmapLevels=4, clipmapUpdateBudgetMs=.001, latticeNodeSigma=6.,
        seed=7631, sdfPrimaryNormals=True, useRussianRoulette=True,
    ))
    for tag in ("color", "nodeStats", "traversalStats"):
        graph.mark_output("GPIS."+tag)
    app.render_graph = graph

    def frame():
        app.frame()
        result = graph.get_output("GPIS.color").to_numpy().reshape(-1, 4).copy()
        assert np.isfinite(result).all()
        def total(name):
            return graph.get_output("GPIS."+name).to_numpy().reshape(-1, 4).sum(axis=0, dtype=np.uint64)
        return result, total("nodeStats"), total("traversalStats")

    frame()  # preview before the first full window
    frame()  # budgeted upload
    totals = np.zeros(4, dtype=np.uint64)
    fine, fast = 0, 0
    first = None
    poses = [(.16, 1.95, 2.21), (.52, 1.9, 1.86), (-.27, 1.68, 1.97), (0., 3.1, 8.), (.16, 1.95, 2.21)]
    for index, pose in enumerate(poses):
        camera.position = f.float3(*pose)
        gp.set_properties(dict(clipmapUpdateBudgetMs=0., randomLatticePhase=index in (1, 2),
                               latticeSpacingInEll=.4 if index == 2 else .5, kernelRadiusInEll=2.5 if index == 2 else 3.))
        # Make the first render after a window move use the cached node path.
        for primary in (True, False):
            gp.set_properties(dict(seed=7631, latticeNodeSigma=6., sdfPrimaryNormals=primary))
            image, nodes, work = frame()
            gp.set_properties(dict(seed=7631, latticeNodeSigma=0.))
            ref, zero, base = frame()
            assert not zero.any()
            if primary:
                assert (ref[:, 3] >= 0).any()
                np.testing.assert_array_equal(ref[:, 3] >= 0, image[:, 3] >= 0)
                if first is None:
                    first = image
                elif index == len(poses)-1:
                    np.testing.assert_array_equal(first, image)
            np.testing.assert_allclose(image, ref, atol=2e-6, rtol=1e-6)
            totals += nodes
            fine += int(base[1])
            fast += int(work[1])
    print("clipmap tests, jumps, crossed planes, conditioned jumps", totals, "convolutions", fine, fast, flush=True)
    assert totals[0] >= totals[1] > 0 and totals[2] > totals[1] and fast < fine
    gp.set_properties(dict(latticeNodeSigma=6., fieldBandSigma=0., sdfPrimaryNormals=True))
    _, nodes, _ = frame()
    assert not nodes.any()
    gp.set_properties(dict(fieldBandSigma=3., densityFirst=True))
    _, nodes, _ = frame()
    assert not nodes.any()
    print("PASS moving clipmap, preview, LOD transitions, changed kernel, random phase, disabled band and raw density")


if __name__ == "__main__":
    check()
