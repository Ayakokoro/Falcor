"""D3D12 smoke test for the integrated graph, guide AOVs and static history."""
from pathlib import Path
from runpy import run_path

import numpy as np
import falcor as f


def test(statistics=False):
    root = Path(__file__).resolve().parents[2]
    make_graph = run_path(str(root / "scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    # Exercise workgroup edges as well as both sky and the textured ground.
    w, h = 126, 63
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    folder = root / "Scene/ChessSet"
    props = dict(sdfFile=str(folder / "ChessSet.gpis"), sdfBSDF="ggx", latticeMode=2, latticeBaseEll=(.2, .02),
                 sdfSunEnabled=True, sdfSkyLighting=True, sdfUseSceneEnvMap=True, sdfGroundEnabled=True,
                 seed=20261024)
    mode = "stat-specular" if statistics else "guided"
    g = make_graph(graph=app.create_render_graph("CompareGPIS"), denoise=mode, **props)
    # The same stochastic renderer with unused guide outputs compiled away.
    bare = g.create_pass("Bare", "LatticeGPISPass", props)
    gp = g.get_pass("GPIS")
    denoise = g.get_pass("Denoise")
    keys = ["GPIS.color", "Bare.color", "GPIS.normalDepth", "GPIS.albedoRoughness", "GPIS.hitInfo",
            "Denoise.output", "Denoise.raw"]
    for key in keys:
        g.mark_output(key)
    if statistics:
        g.mark_output("GPIS.statDepth0")
        g.mark_output("GPIS.statNormal")
    app.render_graph = g
    app.load_scene(folder / "ChessSet.pyscene")
    app.scene.camera.aspectRatio = w/h

    def frame():
        app.frame()
        arrays = [g.get_output(k).to_numpy().reshape(h, w, 4).astype(np.float32) for k in keys]
        assert all(np.isfinite(x).all() for x in arrays)
        np.testing.assert_array_equal(arrays[0], arrays[1], err_msg="Guide outputs changed the camera sample")
        return arrays

    def change(**args):
        for p in (gp, bare):
            p.set_properties(args)

    def stats():
        return np.stack([g.get_output("GPIS."+k).to_numpy().copy() for k in ("statDepth0", "statNormal")])

    frame()
    if statistics:
        before = stats()
        assert np.isfinite(before).all() and np.any(before != 0.)
    change(seed=1234)
    first, _, nd, a, info, filtered, raw = frame()
    np.testing.assert_array_equal(first, raw)
    if statistics:
        np.testing.assert_array_equal(before, stats(), err_msg="Statistical guides depend on the path seed")
    assert not np.array_equal(filtered, raw)
    assert np.all(info[..., 3] == 0) and np.all((info[..., :3] >= 0) & (info[..., :3] <= 1))
    assert np.all((a >= 0) & (a <= 1))
    hits = nd[..., 3] >= 0
    field = info[..., 0] > .5
    assert field.any() and (hits & ~field).any() and not (field & ~hits).any()
    np.testing.assert_allclose(np.linalg.norm(nd[hits, :3], axis=-1), 1., atol=1.e-4)
    denoise.set_properties({"strength": 0., "mode": "plain", "iterations": 1})
    second, _, _, _, _, filtered, raw = frame()
    np.testing.assert_array_equal(filtered, raw)
    np.testing.assert_allclose(raw, .5*(first+second), atol=1.e-6)
    denoise.set_properties({"strength": 1., "mode": mode, "iterations": 5})
    app.scene.camera.position = f.float3(-1.2, 2.35, 4.5)
    moved, _, _, _, _, _, raw = frame()
    np.testing.assert_array_equal(moved, raw, err_msg="Camera motion must discard previous samples")
    if statistics:
        after = stats()
        assert not np.array_equal(after, before), "Camera motion must regenerate the guides"
        denoise.set_properties({"mode": "stat-depth"})
        next_image, _, _, _, _, _, raw = frame()
        np.testing.assert_array_equal(after, stats())
        np.testing.assert_allclose(raw, .5*(moved+next_image), atol=1.e-6)
        change(sdfSunDirection=f.float3(-1., .4, .05))
        denoise.set_properties({"mode": "stat-normal"})
        frame()
        relit = stats()
        np.testing.assert_array_equal(after[0], relit[0])
        assert not np.array_equal(after[1], relit[1]), "The key response did not update"
    for flag in ("sdfPrimaryAlbedo", "sdfPrimaryDistance", "sdfPrimaryNormals", "sdfPrimaryRM"):
        change(**{flag: True})
        for i in range(2):
            source, _, _, _, info, filtered, raw = frame()
            assert np.all(info[..., 3] == 1)
            np.testing.assert_array_equal(filtered, raw)
            if not i:
                np.testing.assert_array_equal(source, raw)
        change(**{flag: False})
    print("PASS", mode, "guide invariance, hit attributes, raw history, reset, strength and debug bypass")


if __name__ == "__main__":
    test()
    test(statistics=True)

