from pathlib import Path
import unittest

import falcor
import numpy as np

from helpers import for_each_device_type


def load_mountain_scene(app, scene):
    app.load_scene(scene / "MountainCloud.pyscene")
    # Keep regression rays fixed when the scene's interactive camera is edited.
    app.scene.camera.position = falcor.float3(0.65, 1.9, 6.3)
    app.scene.camera.target = falcor.float3(0, 1.08, 0)


class TestSpatialGPIS(unittest.TestCase):
    @for_each_device_type
    def test_mountain_and_cloud_share_one_field(self, device):
        scene = Path(__file__).resolve().parents[2] / "Scene" / "MountainCloud"
        app = falcor.Testbed(width=48, height=32, create_window=False, device=device)
        graph = app.create_render_graph("Spatial GPIS")
        gpis = graph.create_pass("GPIS", "LatticeGPISPass", {
            "kernelMode": "spatial",
            "meshFile": str(scene / "Ridge.obj"),
            "cloudDensityFile": str(scene / "CloudBand.vdb"),
            "cloudEnabled": True,
            "clipmapResolution": 65,
            "clipmapLevels": 3,
            "clipmapUpdateBudgetMs": 0,
            "amplitude": 0.004,
            "correlationLength": 0.055,
            "cloudCorrelationLength": 0.045,
            "cloudExtinctionScale": 3.5,
            "seed": 17,
        })
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        load_mountain_scene(app, scene)

        def sample(**changes):
            if changes:
                gpis.set_properties(changes)
            app.frame()
            color = graph.get_output("GPIS.color").to_numpy().copy()
            self.assertTrue(np.isfinite(color).all())
            return color

        combined = sample()
        voxels = sample(visualizeClipmap=True)
        self.assertFalse(np.array_equal(voxels, combined))
        np.testing.assert_array_equal(sample(), voxels)
        np.testing.assert_array_equal(sample(seed=73), voxels)
        rock_voxels = sample(cloudEnabled=False)
        empty_voxels = sample(surfaceEnabled=False)
        cloud_voxels = sample(cloudEnabled=True)
        for component in (rock_voxels, cloud_voxels):
            self.assertFalse(np.array_equal(component, empty_voxels))
            self.assertFalse(np.array_equal(component, voxels))
        np.testing.assert_array_equal(sample(visualizeClipmap=False, surfaceEnabled=True, cloudEnabled=True, seed=17), combined)
        wider_transition = sample(fieldBlendWidth=0.25)
        self.assertFalse(np.array_equal(wider_transition, combined))
        np.testing.assert_array_equal(sample(fieldBlendWidth=0.04), combined)
        mountain = sample(cloudEnabled=False)
        cloud = sample(cloudEnabled=True, surfaceEnabled=False)
        sky = sample(cloudEnabled=False)
        for component in (mountain, cloud):
            self.assertFalse(np.array_equal(component, sky))
            self.assertFalse(np.array_equal(component, combined))
        np.testing.assert_array_equal(sample(surfaceEnabled=True, cloudEnabled=True), combined)
        np.testing.assert_array_equal(sample(cloudExtinctionScale=0.0), mountain)

        # Compare incremental signed-block updates against a fresh tree for the same fine-level window.
        app.scene.camera.position = falcor.float3(0.5, 1.4, 1.8)
        sample(cloudExtinctionScale=3.5, fieldBandSigma=3)
        app.scene.camera.position = falcor.float3(0.7, 1.3, 1.5)
        after_move = sample(seed=17)
        np.testing.assert_array_equal(sample(cloudDensityFile=str(scene / "CloudBand.vdb")), after_move)
        moved_voxels = sample(visualizeClipmap=True)
        app.scene.camera.position = falcor.float3(0.85, 1.3, 1.6)
        sample()
        app.scene.camera.position = falcor.float3(0.7, 1.3, 1.5)
        np.testing.assert_array_equal(sample(), moved_voxels)

    @for_each_device_type
    def test_spatial_field_band(self, device):
        scene = Path(__file__).resolve().parents[2] / "Scene" / "MountainCloud"
        app = falcor.Testbed(width=64, height=48, create_window=False, device=device)
        graph = app.create_render_graph("GPIS field band")
        gpis = graph.create_pass("GPIS", "LatticeGPISPass", {
            "kernelMode": "spatial",
            "meshFile": str(scene / "Ridge.obj"),
            "cloudDensityFile": str(scene / "CloudBand.vdb"),
            "cloudEnabled": True,
            "clipmapResolution": 33,
            "clipmapLevels": 2,
            "clipmapUpdateBudgetMs": 0,
            "amplitude": 0.004,
            "correlationLength": 0.055,
            "cloudAmplitude": 0.095,
            "cloudCorrelationLength": 0.045,
            "cloudExtinctionScale": 3.5,
            "fieldBandSigma": 0,
        })
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        load_mountain_scene(app, scene)
        app.scene.camera.position = falcor.float3(0.5, 1.4, 1.8)

        def render(band, **changes):
            gpis.set_properties(dict(changes, fieldBandSigma=band, seed=17))
            app.frame()
            image = graph.get_output("GPIS.color").to_numpy().copy()
            self.assertTrue(np.isfinite(image).all())
            return image

        reference = render(0)
        # This wide band contains zero everywhere in the sampled noisy field.
        # The indexed traversal must reproduce all primary and conditioned flights.
        np.testing.assert_array_equal(reference, render(1e6))
        original_band = render(3)
        self.assertEqual(gpis.properties["fieldBandSigma"], 3)
        with self.assertRaises(falcor.RuntimeError):
            gpis.set_properties({"fieldBandSigma": -1})
        self.assertEqual(gpis.properties["fieldBandSigma"], 3)
        # A deliberately narrow band removes visible noisy crossings for this fixed flight seed.
        self.assertFalse(np.array_equal(reference, render(0.125)))
        np.testing.assert_array_equal(reference, render(0))
        np.testing.assert_array_equal(original_band, render(3))
        # An overlapping motion and a larger jump both change the ring origins. Look
        # across the fields along the X axis so rays enter nested windows from both sides.
        for x in (0.7, -2.3):
            app.scene.camera.position = falcor.float3(x, 1.1, 0)
            app.scene.camera.target = falcor.float3(0, 1.1, 0)
            from_cache = render(3)
            np.testing.assert_array_equal(from_cache, render(3, cloudDensityFile=str(scene / "CloudBand.vdb")))
        app.scene.camera.position = falcor.float3(0.5, 1.4, 1.8)
        app.scene.camera.target = falcor.float3(0, 1.08, 0)

        wide_voxels = render(3, visualizeClipmap=True)
        self.assertFalse(np.array_equal(wide_voxels, render(0.125)))
        # With zero amplitude everywhere, the field coincides with its trilinear mean.
        deterministic = render(0, visualizeClipmap=False, amplitude=0, cloudAmplitude=0)
        np.testing.assert_array_equal(deterministic, render(3))

        # At these radii the Gaussian has already underflowed before the taper begins.
        # The same noisy field can exercise full evaluation, partially cached support
        # (depending on local ell), and support that always fits the 16-pair window.
        full = render(0, amplitude=0.004, cloudAmplitude=0.095, latticeSpacingInEll=1.0, kernelRadiusInEll=18.0)
        for radius in (13.0, 11.5):
            np.testing.assert_allclose(render(0, kernelRadiusInEll=radius), full, rtol=1e-4, atol=1e-4)

    @for_each_device_type
    def test_russian_roulette(self, device):
        scene = Path(__file__).resolve().parents[2] / "Scene" / "MountainCloud"
        app = falcor.Testbed(width=64, height=48, create_window=False, device=device)
        graph = app.create_render_graph("GPIS Russian roulette")
        gpis = graph.create_pass("GPIS", "LatticeGPISPass", {
            "kernelMode": "spatial",
            "meshFile": str(scene / "Ridge.obj"),
            "surfaceEnabled": False,
            "cloudDensityFile": str(scene / "CloudBand.vdb"),
            "cloudEnabled": True,
            "cloudColor": falcor.float3(0.5, 0.5, 0.5),
            "cloudCorrelationLength": 0.045,
            "cloudExtinctionScale": 3.5,
            "clipmapResolution": 33,
            "clipmapLevels": 2,
            "clipmapUpdateBudgetMs": 0,
        })
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        load_mountain_scene(app, scene)

        def render(**changes):
            gpis.set_properties(dict(changes, seed=17))
            app.frame()
            rgb = graph.get_output("GPIS.color").to_numpy()[..., :3].copy()
            self.assertTrue(np.isfinite(rgb).all())
            return rgb

        self.assertFalse(gpis.properties["useRussianRoulette"])
        self.assertEqual(gpis.properties["russianRouletteStartBounce"], 3)
        reference = render()
        roulette = render(useRussianRoulette=True, russianRouletteStartBounce=1)
        # Matching seeds keep each surviving flight on its reference path.
        self.assertTrue(np.any(np.all(roulette == 0, axis=-1) & np.any(reference > 0, axis=-1)))
        self.assertTrue(np.any(roulette > reference * 1.01))

        delayed = render(russianRouletteStartBounce=20)
        # With 50% albedo, paths carrying this much light escaped before bounce 20.
        bright = np.max(reference, axis=-1) > 0.001
        self.assertTrue(np.any(bright))
        np.testing.assert_array_equal(delayed[bright], reference[bright])
        for invalid in (0, 21):
            with self.assertRaises(falcor.RuntimeError):
                gpis.set_properties({"russianRouletteStartBounce": invalid})
        self.assertEqual(gpis.properties["russianRouletteStartBounce"], 20)
        np.testing.assert_array_equal(render(useRussianRoulette=False, russianRouletteStartBounce=1), reference)

    @for_each_device_type
    def test_budgeted_clipmap_publishes_complete_levels(self, device):
        scene = Path(__file__).resolve().parents[2] / "Scene" / "MountainCloud"
        app = falcor.Testbed(width=48, height=32, create_window=False, device=device)
        graph = app.create_render_graph("Clipmap refinement")
        options = {
            "kernelMode": "spatial",
            "meshFile": str(scene / "Ridge.obj"),
            "cloudEnabled": True,
            "cloudDensityFile": str(scene / "CloudBand.vdb"),
            "clipmapResolution": 33,
            "visualizeClipmap": True,
            "fieldBandSigma": 3,
        }
        # Three levels give the root the same voxel-view color as a single-level graph.
        for name, levels, budget in (("Progressive", 3, 1e-6), ("Reference", 3, 0), ("Root", 1, 0)):
            graph.create_pass(name, "LatticeGPISPass", dict(options, clipmapLevels=levels, clipmapUpdateBudgetMs=budget))
            graph.mark_output(name + ".color")
        app.render_graph = graph
        load_mountain_scene(app, scene)

        def pixels(name):
            return graph.get_output(name + ".color").to_numpy().copy()

        def wait_for_image(expected):
            for _ in range(512):
                app.frame()
                actual = pixels("Progressive")
                self.assertTrue(np.isfinite(actual).all())
                if np.array_equal(actual, expected):
                    return
            self.fail("Clipmap did not converge to the reference at the current camera position")

        app.scene.camera.position = falcor.float3(0.65, 1.9, 20)
        app.frame()
        preview = pixels("Progressive")
        self.assertTrue(np.isfinite(preview).all())
        self.assertGreater(np.ptp(preview[..., :3]), 0)
        root_image = pixels("Root")
        np.testing.assert_array_equal(root_image, pixels("Reference"))
        self.assertFalse(np.array_equal(preview, root_image))
        wait_for_image(root_image)

        # While the first child is only partially filled, every ray still sees the complete root.
        app.scene.camera.position = falcor.float3(0.5, 1.4, 1.8)
        app.frame()
        np.testing.assert_array_equal(pixels("Progressive"), pixels("Root"))
        self.assertFalse(np.array_equal(pixels("Root"), pixels("Reference")))

        # Retarget a pending refill, then exercise an overlapping window shift after publication.
        for position in ((-0.8, 1.65, 1.65), (-0.45, 1.65, 1.4)):
            app.scene.camera.position = falcor.float3(*position)
            graph.get_pass("Reference").set_properties({"cloudDensityFile": options["cloudDensityFile"]})
            app.frame()
            wait_for_image(pixels("Reference"))

        # Switching to unlimited finishes pending work in this frame. Restoring the budget keeps it valid.
        app.scene.camera.position = falcor.float3(0.9, 1.5, 1.75)
        app.frame()
        progressive = graph.get_pass("Progressive")
        progressive.set_properties({"clipmapUpdateBudgetMs": 0})
        app.frame()
        np.testing.assert_array_equal(pixels("Progressive"), pixels("Reference"))
        progressive.set_properties({"clipmapUpdateBudgetMs": 2})
        app.frame()
        np.testing.assert_array_equal(pixels("Progressive"), pixels("Reference"))

        app.scene.camera.position = falcor.float3(0.65, 1.9, 20)
        app.frame()
        np.testing.assert_array_equal(pixels("Progressive"), root_image)

        # At the last completed near window, trace the actual random field with the same seed.
        app.scene.camera.position = falcor.float3(0.9, 1.5, 1.75)
        app.frame()
        wait_for_image(pixels("Reference"))
        for name in ("Progressive", "Reference"):
            graph.get_pass(name).set_properties({"visualizeClipmap": False, "seed": 23})
        app.frame()
        np.testing.assert_array_equal(pixels("Progressive"), pixels("Reference"))
