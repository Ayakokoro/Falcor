"""Analytical checks for the Poplar fit and the optional cut faces in both passes."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import Bake


def counts():
    a = np.random.default_rng(9646).random((75, 75, 75)) < .97
    p, stats = Bake.observations(a, [4, 8])
    for cells in stats:
        for axis, b in enumerate([np.moveaxis(a, i, -1) for i in (2, 1, 0)]):
            for i, d in enumerate(Bake.LAGS):
                intervals = np.lib.stride_tricks.sliding_window_view(b, d+1, axis=-1)
                expected = [2*intervals.all(-1).sum(), b[..., d:].sum()+b[..., :-d].sum()]
                measured = stats[cells][axis, i].sum(axis=(1, 2, 3), dtype=float)
                np.testing.assert_allclose(measured, expected, rtol=1.e-6)
        assert np.all((p[cells] >= 0.) & (p[cells] <= 1.00001))
    # Check storage orientation and local weighting with an asymmetric block.
    b = np.zeros((15, 15, 15))
    b[10, 3, 7] = 1.
    w = Bake.weights(8, 15)
    np.testing.assert_allclose(Bake.project(b, w), np.einsum('i,j,k->ijk', w[:,10], w[:,3], w[:,7]))
    print('Free runs, denominator, axis order and both ray directions passed.')


def gpu():
    import falcor as f
    from RenderGPIS import setup, SCENE, view
    app = f.Testbed(width=48, height=48, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    view(app.scene.camera, 0.)
    with tempfile.TemporaryDirectory() as folder:
        # Far outside the 3-sigma band. With clipping disabled the solid
        # control retains a stochastic interior hazard only in Macrofacet.
        p = np.zeros((125, 14))
        p[:, 0] = .01
        p[:, 2:5] = p[:, 8:11] = 400.
        rgb = np.zeros((125, 36))
        rgb[:, :3] = .5
        for method in ('macro', 'single'):
            for n, sign in ((4, -1.), (5, 1.)):
                Bake.write_grid(Path(folder)/f'{method}-{n}.gpis', [-.5]*3, .25,
                                np.full((5,)*3, sign*.12), (np.arange(125), p, rgb))
            graph = app.create_render_graph(method)
            gp, _ = setup(graph, method, 4, Path(folder))
            app.render_graph = graph
            for enabled, key in [(True, 4), (True, 5), (False, 4), (True, 4)]:
                gp.set_properties(dict(sdfPrimaryNormals=True, jointClipToBounds=enabled,
                                       sdfFile=str(Path(folder)/f'{method}-{key}.gpis')))
                app.frame()
                a = graph.get_output('GPIS.color').to_numpy().reshape(48,48,4)
                center = a[16:32,16:32]
                if enabled and key == 4:
                    assert (center[...,2] == 1.).all()
                    assert ((center[...,3] >= 3.4999) & (center[...,3] <= 3.52)).all()
                elif key == 4 and method == 'macro':
                    assert (center[...,3] > 0.).any()
                    assert (center[...,2] != 1.).any()
                else:
                    assert (a[...,3] == -1.).all(), (method, enabled, key)
            print(method, 'solid, void and unclipped controls passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    counts()
    if args.gpu:
        gpu()
