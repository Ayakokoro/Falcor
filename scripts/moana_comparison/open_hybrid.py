"""Open the Moana ocean/voxel scene in a fresh Mogwai window."""
import os
from pathlib import Path

from falcor import RenderGraph, createPass

forest = globals().get("moana_forest", False)
native = globals().get("moana_native", False)
wide = native or forest or globals().get("moana_wide", False)
width, height = (1280, 540) if wide else (1920, 1080)
graph_name = "Moana hybrid 1280x540" if wide else "Moana hybrid"
camera_file = "wide.pyscene" if wide else "aerial.pyscene"
exposure = 1.5
if forest:
    graph_name = "Moana forest 1280x540"
    camera_file = "forest.pyscene"
    exposure = 2.75
elif native:
    graph_name = "Moana original sky and six quads"
    camera_file = "native.pyscene"
    exposure = 0.0
folder = Path(__file__).resolve().parent
refined = folder / "scene-refined.json"
if not (folder / "scene-hybrid.json").is_file():
    folder = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes")) / "hybrid"
if (forest or native) and "moana_subset" in globals():
    import hashlib
    manifest = Path(moana_subset).resolve(strict=True)
    prefix = "Moana native subset " if native else "Moana M1 subset "
    graph_name = prefix + hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
elif forest and refined.is_file():
    graph_name = "Moana refined forest 1280x540"
    manifest = refined
else:
    manifest = (folder / "scene-hybrid.json").resolve(strict=True)
if m.activeGraph is not None and m.activeGraph.name != graph_name:
    raise RuntimeError("Open the Moana script in a fresh Mogwai window to avoid loading the island twice.")

if wide:
    m.resizeFrameBuffer(width, height)
if m.activeGraph is None:
    previous_root = os.environ.get("MOANA_GRIDS")
    try:
        os.environ["MOANA_GRIDS"] = str(folder.parent)
        m.loadScene(str(folder / camera_file))
    finally:
        if previous_root is None:
            os.environ.pop("MOANA_GRIDS", None)
        else:
            os.environ["MOANA_GRIDS"] = previous_root
    settings = m.scene.renderSettings
    settings.useAnalyticLights = native
    settings.useEmissiveLights = False
    settings.useEnvLight = True
    m.scene.renderSettings = settings
    g = RenderGraph(graph_name)
    g.addPass(createPass("RayMarchingPass", {
        "voxelScene": str(manifest), "outputResolution": 1280 if wide else 0, "drawMode": 0,
        "maxBounce": 0, "showEnvironmentBackground": True, "lambertDiffuse": native,
    }), "Ray")
    g.addPass(createPass("AccumulatePass", {
        "precisionMode": "Single", "autoReset": True, "maxFrameCount": globals().get("moana_spp", 1024),
        "outputFormat": "RGBA32Float", "outputSize": "Fixed", "fixedOutputSize": [width, height],
    }), "Average")
    g.addPass(createPass("ToneMapper", {
        "useSceneMetadata": False, "autoExposure": False, "operator": "Linear",
        "exposureCompensation": exposure,
    }), "Preview")
    g.addEdge("Ray.color", "Average.input")
    g.addEdge("Average.output", "Preview.src")
    g.markOutput("Preview.dst")
    m.addGraph(g)
    m.setActiveGraph(g)
if native:
    m.scene.camera = next(camera for camera in m.scene.cameras if camera.name == "Frame 90")
else:
    m.scene.camera = m.scene.cameras[0 if wide else 4]
m.scene.camera.aspectRatio = width / height
