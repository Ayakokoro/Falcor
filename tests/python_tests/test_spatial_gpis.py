from pathlib import Path
import unittest

import falcor
import numpy as np

from helpers import for_each_device_type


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
            "amplitude": 0.004,
            "correlationLength": 0.055,
            "cloudCorrelationLength": 0.045,
            "cloudExtinctionScale": 3.5,
            "seed": 17,
        })
        graph.mark_output("GPIS.color")
        app.render_graph = graph
        app.load_scene(scene / "MountainCloud.pyscene")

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

        # Enter a fine level, move its window, then compare with a freshly populated clipmap.
        app.scene.camera.position = falcor.float3(0.5, 1.4, 1.8)
        sample(cloudExtinctionScale=3.5)
        app.scene.camera.position = falcor.float3(0.7, 1.3, 1.5)
        after_move = sample(seed=17)
        np.testing.assert_array_equal(sample(cloudDensityFile=str(scene / "CloudBand.vdb")), after_move)
        moved_voxels = sample(visualizeClipmap=True)
        app.scene.camera.position = falcor.float3(0.85, 1.3, 1.6)
        sample()
        app.scene.camera.position = falcor.float3(0.7, 1.3, 1.5)
        np.testing.assert_array_equal(sample(), moved_voxels)
