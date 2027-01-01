"""Open Mirror Court in Mogwai with four voxel buildings and the original GLB camera."""
from pathlib import Path
import json
import struct

from falcor import RenderGraph, createPass


SCENE = Path("Scene/Skyscraper/Skyscraper_Hybrid.pyscene")
ROOT = next(p for p in Path(__file__).resolve().parents if (p / SCENE).is_file())
ASSETS = ROOT / "resource/comparison_bakes/Skyscraper/instanced-512-cubic"
MAX_BOUNCE = 3  # Set to 0 for direct lighting only.


def camera_aspect():
    # ground.glb retains the exact camera and its transform from the source GLB.
    path = ASSETS / "ground.glb"
    with path.open("rb") as f:
        magic, version, _, size, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError(f"Invalid GLB header in {path}")
        doc = json.loads(f.read(size))
    node, = [doc["nodes"][i] for i in doc["scenes"][doc.get("scene", 0)]["nodes"]
             if "camera" in doc["nodes"][i]]
    return doc["cameras"][node["camera"]]["perspective"]["aspectRatio"]


def open_skyscraper(mogwai, bounces=MAX_BOUNCE, manifest=ASSETS / "instances.json", *, square_size=None):
    for path in (manifest, ASSETS / "ground.glb"):
        if not path.is_file():
            raise FileNotFoundError(f"Run scripts/python/bake_skyscraper.py first. Missing {path}")
    aspect = 1.0 if square_size else camera_aspect()
    height = square_size or 896
    mogwai.resizeFrameBuffer(round(height * aspect), height)
    mogwai.loadScene(str(ROOT / SCENE))
    graph = RenderGraph("Skyscraper - Mirror Court")
    graph.addPass(createPass("RayMarchingPass", {
        "voxelScene": str(manifest), "autoLoad": True, "outputResolution": square_size or 1024, "useSceneMeshes": True,
        "showEnvironmentBackground": True, "internalVisibilityMode": 1, "drawMode": 0, "maxBounce": bounces,
    }), "Ray")
    graph.addPass(createPass("RenderToViewportPass"), "Viewport")
    graph.addPass(createPass("AccumulatePass", {
        "precisionMode": "Single", "autoReset": True, "maxFrameCount": 512, "outputFormat": "RGBA32Float",
    }), "Average")
    graph.addPass(createPass("ToneMapper", {
        "autoExposure": False, "exposureCompensation": 0.0, "operator": "Aces", "outputFormat": "RGBA8UnormSrgb",
    }), "Display")
    graph.addEdge("Ray.color", "Viewport.input")
    graph.addEdge("Viewport.output", "Average.input")
    graph.addEdge("Average.output", "Display.src")
    graph.markOutput("Display.dst")
    mogwai.addGraph(graph)
    mogwai.setActiveGraph(graph)
    # Attaching the graph can reset the aspect ratio to the internal ray buffer's.
    mogwai.scene.camera.aspectRatio = aspect
    return graph


if "m" in globals():
    open_skyscraper(m)
