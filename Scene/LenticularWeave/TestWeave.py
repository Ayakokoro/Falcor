"""Analytic, convergence and optional Falcor smoke tests for the weave fixture."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import struct
import tempfile

import numpy as np

from Generate import FIELD, HERE, OUT, SCENE, WIDTH, FOLDS, YARNS, atlas, asset_dir, fit, generate, linear, profile
from Reference import envelope, project
from Report import mask


def fit_checks():
    pitch = WIDTH/FOLDS
    for yarn in (0., .85, 2.):
        x, y, sides = profile(yarn_slope=yarn)
        params = fit(x, y)
        np.testing.assert_allclose(params["slope_l"], 1.)
        np.testing.assert_allclose(params["slope_s"], yarn, atol=1.e-10)
        np.testing.assert_allclose(params["sigma"]**2, (pitch**2/48)*(1+(yarn/YARNS)**2))
        np.testing.assert_allclose(params["ell_l"], pitch / np.sqrt(48))
        np.testing.assert_allclose((params["sigma"]/params["ell"])**2, 1+yarn**2)
        np.testing.assert_allclose(params["fold_fraction"], 1./(1+yarn**2))
        np.testing.assert_allclose(np.mean((np.diff(y) < 0) != (sides != 0)), 0. if yarn < 1 else .5)
    # On a folded but monotone projection, the total visible width equals
    # the silhouette width. Test both traversal directions with overhangs.
    for s, values in [(-1, [0., 2., 1., 3., 4.]), (1, [0., 2., 1., 3., 4.])]:
        _, lengths = envelope(np.array(values), s)
        np.testing.assert_allclose(lengths.sum(), 4.)
        np.testing.assert_allclose(lengths, [2, 0, 1, 1] if s < 0 else [1, 0, 2, 1])
    print("Geometry, moment matching and visibility checks passed.", flush=True)


def quadrature_checks():
    # A separate, denser quadrature. No GPU or Falcor required.
    texture = linear(atlas())
    for slope in (.85, 2.):
        folder = asset_dir(slope) / "views/x+45"
        with np.load(folder / "integrated.npz") as cached:
            rgba = cached["rgba"]
            order, vertical = int(cached["order"]), int(cached["vertical"])
        with np.load(folder / "flat.npz") as flat:
            roi = mask(flat["rgba"][..., 3])
        args = SimpleNamespace(height=len(rgba), width=rgba.shape[1], yarn_slope=slope)
        dense = project(args, 45, False, texture, 20., 1.4, 2*order, 2*vertical)
        error = np.mean(abs(rgba[roi, :3]/rgba[roi, 3:4] - dense[roi, :3]/dense[roi, 3:4]))
        print(f"slope {slope:g}, doubled quadrature, interior RGB MAE {error:.7f}", flush=True)
        if not error < .0005:
            raise ValueError("Reference quadrature needs refinement")


def gpu_checks():
    import falcor as f
    from RenderGPIS import SEED, setup, view

    if not FIELD.exists():
        generate(False)
    w, h = 128, 80
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    view(app.scene.camera, -45)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmp = Path(tmp)
        source = FIELD.read_bytes()
        offset = source.index(b"LWV1")
        assert source[offset:offset+4] == b"LWV1"
        legacy = tmp / "legacy.gpis"
        legacy.write_bytes(source[:offset])
        clipped = tmp / "clipped.gpis"
        dim = struct.unpack_from("<3I", source, 12)
        clipped.write_bytes(source[:offset] + struct.pack("<4s3f", b"CLIP", *(n-1 for n in dim)))
        truncated = tmp / "truncated.gpis"
        truncated.write_bytes(source[:offset+10])
        for macro in (False, True):
            graph = app.create_render_graph(f"Switch-{macro}")
            gp, _ = setup(graph, macro=macro, raw=True)
            app.render_graph = graph

            def sample(path, **extra):
                gp.set_properties(dict(sdfFile=str(path), seed=SEED, **extra))
                app.frame()
                rgb = graph.get_output("GPIS.color").to_numpy().reshape(h, w, 4).copy()
                if not np.isfinite(rgb).all() or not np.any(rgb[..., 3] > 0):
                    raise RuntimeError(f"Invalid output from {path}")
                return rgb

            base = sample(FIELD)
            old = sample(legacy)
            if not macro and gp.properties["latticeMode"] != 0:
                raise ValueError("The two-level evaluator leaked into the legacy scene")
            np.testing.assert_array_equal(base, sample(FIELD))
            np.testing.assert_array_equal(old, sample(legacy))
            np.testing.assert_array_equal(old, sample(clipped))
            if not macro:
                for mode in (1, 2):
                    sample(legacy, latticeMode=mode)
            try:
                gp.set_properties(dict(sdfFile=str(truncated)))
            except f.RuntimeError as err:
                if "Truncated" not in str(err):
                    raise
            else:
                raise RuntimeError("Invalid trailer accepted")
            np.testing.assert_array_equal(base, sample(FIELD))
            coffee = HERE.parent / "CoffeeMug" / "CoffeeMug.gpis"
            # CoffeeMug contains zero amplitudes. The fixed-majorant pass
            # requires positive sigma, so exercise it on the smooth knot.
            if not macro and coffee.exists():
                cam = app.scene.camera
                cam.position = f.float3(0, 1.1, 3.3)
                cam.target = f.float3(.1, 1.1, 0.)
                cam.up = f.float3(0, 1, 0)
                cam.focalLength = 30.
                mug = sample(coffee)
                view(cam, -45)
                np.testing.assert_array_equal(base, sample(FIELD))
                print("CoffeeMug coverage", float(mug[..., 3].mean()), flush=True)
            knot = OUT.parent / "kernel-study/fields/surface_one.gpis"
            if macro and knot.exists():
                cam = app.scene.camera
                cam.position = f.float3(0., 0., 7.5)
                cam.target = f.float3(0.)
                cam.up = f.float3(0, 1, 0)
                cam.focalLength = 52.
                surface = sample(knot)
                view(cam, -45)
                np.testing.assert_array_equal(base, sample(FIELD))
                print("Knot coverage", float(surface[..., 3].mean()), flush=True)
            print("Legacy reload, malformed input and weave round trip passed", "Macrofacet" if macro else "Lattice", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--quadrature", action="store_true")
    args = parser.parse_args()
    fit_checks()
    if args.gpu:
        gpu_checks()
    if args.quadrature:
        quadrature_checks()
