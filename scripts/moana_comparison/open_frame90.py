"""Open the locally refined Frame 90 view in Mogwai at 1280 x 540."""
import json
import math
import os
from pathlib import Path
import runpy

from falcor import float3


folder = Path(__file__).resolve().parent
root = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
view = json.loads((root / "comparison/frame90-1024spp/camera.json").read_text())
runpy.run_path(str(folder / "open_hybrid.py"), init_globals={
    "m": m, "moana_forest": True, "moana_subset": folder / "scene-frame90.json",
})
ray = m.activeGraph.get_pass("Ray")
ray.set_properties({"lambertDiffuse": True})
if not ray.properties.get("lambertDiffuse"):
    raise RuntimeError("This RayMarchingPass does not support lambertDiffuse")

m.scene.camera = m.scene.cameras[1]
cam = m.scene.camera
cam.position = float3(*view["eye"])
cam.target = float3(*view["target"])
cam.up = float3(*view["up"])
cam.nearPlane = 2.0
cam.farPlane = 100000.0
cam.focalDistance = view["focus"]
cam.apertureRadius = 0.0
cam.frameHeight = view["frameHeight"]
cam.aspectRatio = 1280 / 540
cam.focalLength = 0.5 * cam.frameHeight * cam.aspectRatio / math.tan(math.radians(view["fov"]) * 0.5)
