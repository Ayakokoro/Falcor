"""Load the Moana grid once and switch viewpoints through Scene > Selected Camera."""
import os
from pathlib import Path

from falcor import RenderGraph, createPass

folder = Path(__file__).resolve().parent
root = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
reuse = (m.scene is not None and m.activeGraph is not None
         and m.activeGraph.name in ("Moana aerial", "Moana world-space subscene grids", "Voxelization"))
m.loadScene(str(folder / "aerial.pyscene"))
settings = m.scene.renderSettings
settings.useAnalyticLights = False
settings.useEmissiveLights = False
settings.useEnvLight = True
m.scene.renderSettings = settings

# Reuse the resident voxel buffers when changing cameras in an open Moana session.
if reuse:
    # A square preview pass overrides the first camera's aspect on scene load.
    # The viewport displays that preview across the 16:9 window.
    m.scene.camera.aspectRatio = 16.0 / 9.0
else:
    g = RenderGraph("Moana aerial")
    g.addPass(createPass("RayMarchingPass", {
        "voxelScene": str(root / "scene.json"), "outputResolution": 0,
        "maxBounce": 0, "drawMode": 0, "showEnvironmentBackground": True,
    }), "Ray")
    g.addPass(createPass("AccumulatePass", {
        "precisionMode": "Single", "autoReset": True, "maxFrameCount": 1024,
        "outputFormat": "RGBA32Float", "outputSize": "Fixed", "fixedOutputSize": [1920, 1080],
    }), "Average")
    g.addPass(createPass("ToneMapper", {
        "useSceneMetadata": False, "autoExposure": False, "operator": "Linear",
        "exposureCompensation": 1.5,
    }), "Preview")
    g.addEdge("Ray.color", "Average.input")
    g.addEdge("Average.output", "Preview.src")
    g.markOutput("Preview.dst")
    m.addGraph(g)
    m.setActiveGraph(g)
