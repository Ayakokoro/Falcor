"""Open Flock in Mogwai with the original camera, triangle hill and instanced voxels.

FLOCK_SCENE selects a voxel manifest. Relative paths start at the Falcor root.
Set FLOCK_GROUND=0 for voxels only. FLOCK_AREA_SCALE, FLOCK_SUN_SCALE and
FLOCK_ENV_SCALE independently scale the light groups, with 0 disabling a group.
FLOCK_FSTOP defaults to the Blender setting of 0.79. Use 0 for a pinhole.
"""
import os
from pathlib import Path

from falcor import RenderGraph, createPass


ROOT = Path(__file__).resolve().parents[2]
SCENE = Path(__file__).with_name("Flock_Hybrid.pyscene")
ASSETS = ROOT / "resource/comparison_bakes/Flock-100M"


def open_flock(mogwai):
    manifest = (ROOT / os.getenv("FLOCK_SCENE", str(ASSETS / "scene.json"))).resolve(strict=True)
    if manifest.suffix.lower() != ".json":
        raise ValueError("FLOCK_SCENE must point to a voxel scene JSON manifest")
    for asset in (ASSETS / "ground.glb", ASSETS / "forest.exr"):
        if not asset.is_file():
            raise FileNotFoundError(asset)
    height = int(os.getenv("FLOCK_HEIGHT", "1080"))
    if height <= 0 or height % 2 or height > 1080:
        raise ValueError("FLOCK_HEIGHT must be an even number in [2, 1080]")
    width = 3 * height // 2
    # The 1280 preset forces a widescreen projection. The 1920x1080 ray
    # buffer preserves the camera aspect, then Viewport maps it to 1620x1080.
    preset = 512 if width <= 512 else 1024 if width <= 1024 else 0
    mogwai.resizeFrameBuffer(width, height)
    mogwai.loadScene(str(SCENE.resolve()))
    graph = RenderGraph("Flock - instanced voxels")
    graph.addPass(createPass("RayMarchingPass", {
        "voxelScene": str(manifest), "autoLoad": True, "outputResolution": preset,
        "useSceneMeshes": os.getenv("FLOCK_GROUND", "1") != "0",
        "showEnvironmentBackground": True, "internalVisibilityMode": 1, "drawMode": 0,
        "maxBounce": int(os.getenv("FLOCK_BOUNCES", "0")),
        "stochasticTraversal": True, "stochasticTraversalReference": False,
    }), "Ray")
    return add_display(mogwai, graph, "Ray.color")


def add_display(mogwai, graph, color):
    """Use the same viewport filter, accumulation and exposure for both renderers."""
    graph.addPass(createPass("RenderToViewportPass"), "Viewport")
    graph.addPass(createPass("AccumulatePass", {
        "precisionMode": "Single", "enabled": True, "autoReset": True,
        "maxFrameCount": max(512, int(os.getenv("FLOCK_SPP", "64"))),
        "outputFormat": "RGBA32Float",
    }), "Average")
    graph.addPass(createPass("ToneMapper", {
        "autoExposure": False, "useSceneMetadata": False, "operator": "Aces",
        "exposureCompensation": float(os.getenv("FLOCK_EXPOSURE", "0")),
        "outputFormat": "RGBA8UnormSrgb",
    }), "Display")
    graph.addEdge(color, "Viewport.input")
    graph.addEdge("Viewport.output", "Average.input")
    graph.addEdge("Average.output", "Display.src")
    graph.markOutput("Display.dst")
    mogwai.addGraph(graph)
    mogwai.setActiveGraph(graph)
    # Some ray buffer presets reset this on attachment.
    mogwai.scene.camera.aspectRatio = 1.5
    return graph


if "m" in globals():
    open_flock(m)
