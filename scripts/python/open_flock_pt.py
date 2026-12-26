"""Open the full Flock GLB in Mogwai with Falcor's triangle PathTracer."""
import os
from pathlib import Path
import runpy

from falcor import RenderGraph, createPass, uint2


shared = runpy.run_path(str(Path(__file__).with_name("open_flock_voxels.py")))
GLB = shared["ROOT"] / "Scene/Flock/Flock-100M.glb"


def open_flock(mogwai):
    height = int(os.getenv("FLOCK_HEIGHT", "1080"))
    if height <= 0 or height % 2 or height > 1080:
        raise ValueError("FLOCK_HEIGHT must be an even number in [2, 1080]")
    width = 3 * height // 2
    mogwai.resizeFrameBuffer(width, height)
    previous = os.environ.get("FLOCK_FULL_GLB")
    try:
        os.environ["FLOCK_FULL_GLB"] = "1"
        mogwai.loadScene(str(shared["SCENE"].resolve()))
    finally:
        if previous is None:
            os.environ.pop("FLOCK_FULL_GLB", None)
        else:
            os.environ["FLOCK_FULL_GLB"] = previous
    # Match the ray buffer presets in open_flock_voxels.
    dims = (512, 512) if width <= 512 else (1024, 1024) if width <= 1024 else (1920, 1080)
    size = dict(outputSize="Fixed", fixedOutputSize=uint2(*dims))
    bounces = int(os.getenv("FLOCK_BOUNCES", "0"))
    graph = RenderGraph("Flock - triangle PathTracer")
    graph.addPass(createPass("VBufferRT", {
        **size, "samplePattern": "Stratified", "sampleCount": 512,
        "useDOF": True, "useAlphaTest": True,
    }), "Primary")
    graph.addPass(createPass("PathTracer", {
        **size, "samplesPerPixel": 1, "maxSurfaceBounces": bounces,
        "maxDiffuseBounces": bounces, "maxSpecularBounces": bounces, "maxTransmissionBounces": bounces,
        "useNEE": True, "useMIS": True, "useBSDFSampling": True, "useRussianRoulette": False,
        "useRTXDI": False, "colorFormat": "RGBA32F",
    }), "PT")
    for channel in ("vbuffer", "viewW", "mvec"):
        graph.addEdge("Primary." + channel, "PT." + channel)
    return shared["add_display"](mogwai, graph, "PT.color")


if "m" in globals():
    open_flock(m)
