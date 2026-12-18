"""Open Avenue in Mogwai with instanced voxel buildings and textured triangle streets.

Uses the existing Avenue lighting preset and camera 03 from the new GLB.
Toggle 'Scene triangle meshes' in RayMarchingPass for a buildings-only view.
"""
import json
import math
import struct
from pathlib import Path

from falcor import RenderGraph, createPass, float3


# Mogwai can open either this source script or the copy deployed under bin/Release.
SCENE = Path("Scene/Avenue/Avenue_Hybrid.pyscene")
ROOT = next((p for p in Path(__file__).resolve().parents if (p / SCENE).is_file()), None)
if ROOT is None:
    raise FileNotFoundError(f"Cannot locate {SCENE} above {__file__}")
ASSETS = ROOT / "resource/comparison_bakes/Avenue/objects-max256-to32"


def set_avenue_camera(camera, name="03 - Glass avenue"):
    # Read the source camera copied into the compact ground export. glTF
    # cameras look down -Z with +Y up. All six are root TRS nodes.
    with (ASSETS / "ground.glb").open("rb") as f:
        magic, version, _, size, chunk = struct.unpack("<4sIII4s", f.read(20))
        assert (magic, version, chunk) == (b"glTF", 2, b"JSON")
        doc = json.loads(f.read(size))
    node, = [doc["nodes"][i] for i in doc["scenes"][doc["scene"]]["nodes"]
             if doc["nodes"][i].get("name") == name]
    assert "matrix" not in node and node.get("scale", [1, 1, 1]) == [1, 1, 1]
    x, y, z, w = node["rotation"]
    position = float3(*node["translation"])
    camera.position = position
    camera.target = position - float3(2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y))
    camera.up = float3(2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w))
    settings = doc["cameras"][node["camera"]]["perspective"]
    camera.frameHeight = 24.0
    camera.focalLength = 12.0 / math.tan(settings["yfov"] / 2)
    camera.nearPlane = settings["znear"]
    camera.farPlane = settings["zfar"]
    camera.aspectRatio = settings["aspectRatio"]


def open_avenue(mogwai):
    manifest = ASSETS / "instances.json"
    for asset in (manifest, ASSETS / "ground.glb"):
        if not asset.is_file():
            raise FileNotFoundError(f"Run bake_avenue.py first. Missing {asset}")
    mogwai.resizeFrameBuffer(1024, 640)
    mogwai.loadScene(str(ROOT / SCENE))
    graph = RenderGraph("Avenue - voxel buildings and triangle streets")
    graph.addPass(createPass("RayMarchingPass", {
        "voxelScene": str(manifest), "outputResolution": 1024, "autoLoad": True,
        "useSceneMeshes": True, "showEnvironmentBackground": True, "internalVisibilityMode": 1,
        "drawMode": 0, "maxBounce": 0,
    }), "Ray")
    graph.addPass(createPass("RenderToViewportPass"), "Viewport")
    graph.addPass(createPass("AccumulatePass", {
        "precisionMode": "Single", "enabled": True, "autoReset": True, "maxFrameCount": 1024,
    }), "Average")
    graph.addPass(createPass("ToneMapper", {
        "autoExposure": False, "exposureCompensation": 0.0, "operator": "Aces",
        "outputFormat": "RGBA8UnormSrgb",  # Keep RGB order for texture readback.
    }), "Display")
    graph.addEdge("Ray.color", "Viewport.input")
    graph.addEdge("Viewport.output", "Average.input")
    graph.addEdge("Average.output", "Display.src")
    graph.markOutput("Display.dst")
    mogwai.addGraph(graph)
    mogwai.setActiveGraph(graph)
    set_avenue_camera(mogwai.scene.camera)
    return graph


if "m" in globals():
    open_avenue(m)
