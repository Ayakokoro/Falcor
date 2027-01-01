"""Open the Avenue overview in stock Mogwai. Move with the usual camera controls.

The interactive preview uses a 1024-square RayMarchingPass shown at 1024x640.
The offline comparison casts native 1024x640 rays and uses Lambert + GGX.
Stock Mogwai offers Frostbite diffuse + GGX or diffuse-only Lambert.
"""
import math
import runpy
from pathlib import Path

from falcor import float3


AVENUE = runpy.run_path(str(Path(__file__).resolve().with_name("open_avenue_voxels.py")))
CAMERA = {
    "position": [-270.81475830078125, 2422.622802734375, 1624.352294921875],
    "target": [325.0, 55.0, 455.0],
    "up": [0.3970690369606018, 0.48480960726737976, -0.7792918682098389],
    "focalLength": 105.0,
    "frameHeight": 24.0,
    "aspectRatio": 1.600000023841858,
    "farPlane": 15000.0,
    "apertureRadius": 0.0,
    # Use a less extreme far/near ratio for the stock float32 inverse view-projection.
    # Offline rays use the camera basis and a 0.1 near plane. No buildings are this close.
    "nearPlane": 10.0,
}


def open_avenue_overview(mogwai, coverage_blend=0.30):
    view = CAMERA
    graph = AVENUE["open_avenue"](mogwai)
    scene = mogwai.scene
    camera = scene.camera
    # Apply the saved view once, leaving the interactive controller in charge.
    camera.position = float3(*view["position"])
    camera.target = float3(*view["target"])
    camera.up = float3(*view["up"])
    camera.frameHeight = view["frameHeight"]
    camera.aspectRatio = view["aspectRatio"]  # Also sets frameWidth.
    camera.focalLength = view["focalLength"]
    camera.nearPlane = view["nearPlane"]
    camera.farPlane = view["farPlane"]
    camera.apertureRadius = view["apertureRadius"]
    scene.cameraSpeed = 100.0

    # The ray cone uses the internal height. Exact compensation for 640
    # visible rows would need a threshold of 0.884. The pass allows [1, 2],
    # so 1 gives the closest available switch at 1.6 cells per display pixel.
    graph.get_pass("Ray").set_properties({
        "forcedLOD": -1,
        "lodSwitchThreshold": max(1.0, math.sqrt(2) * 640 / 1024),
        # This view benefits from filling part of the uncovered fraction on building surfaces.
        "coverageBlend": coverage_blend,
        "lambertDiffuse": False,  # The stock Lambert-only switch disables GGX.
    })
    return graph


if "m" in globals():
    open_avenue_overview(m)
