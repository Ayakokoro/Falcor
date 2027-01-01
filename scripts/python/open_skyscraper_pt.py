"""Mogwai reference views for the original triangle geometry of Mirror Court."""
from pathlib import Path

from falcor import RenderGraph, createPass, uint2


SCENE = Path("Scene/Skyscraper/skyscraper.pyscene")
ROOT = next(p for p in Path(__file__).resolve().parents if (p / SCENE).is_file())
SPP = 512


def pt_graph(bounces, resolution=1024):
    name = "Direct" if bounces == 0 else f"{bounces} bounces"
    graph = RenderGraph("Skyscraper PT - " + name)
    # Use the same ray buffer and viewport filtering as the voxel renderer.
    size = dict(outputSize="Fixed", fixedOutputSize=uint2(resolution, resolution))
    graph.addPass(createPass("VBufferRT", {
        **size,
        "samplePattern": "Stratified", "sampleCount": SPP, "useDOF": False, "useAlphaTest": True,
    }), "Primary")
    graph.addPass(createPass("PathTracer", {
        **size,
        "samplesPerPixel": 1, "maxSurfaceBounces": bounces, "maxDiffuseBounces": bounces,
        "maxSpecularBounces": bounces, "maxTransmissionBounces": bounces,
        "useNEE": True, "useMIS": True, "useBSDFSampling": True, "useRussianRoulette": False,
        "useRTXDI": False, "colorFormat": "RGBA32F",
    }), "PT")
    graph.addPass(createPass("RenderToViewportPass"), "Viewport")
    graph.addPass(createPass("AccumulatePass", {
        "enabled": True, "autoReset": True, "precisionMode": "Single", "maxFrameCount": SPP,
        "outputFormat": "RGBA32Float",
    }), "Average")
    graph.addPass(createPass("ToneMapper", {
        "autoExposure": False, "exposureCompensation": 0.0, "operator": "Aces", "outputFormat": "RGBA8UnormSrgb",
    }), "Display")
    for channel in ("vbuffer", "viewW", "mvec"):
        graph.addEdge("Primary." + channel, "PT." + channel)
    graph.addEdge("PT.color", "Viewport.input")
    graph.addEdge("Viewport.output", "Average.input")
    graph.addEdge("Average.output", "Display.src")
    graph.markOutput("Display.dst")
    return graph


def open_skyscraper_pt(mogwai, scene_path=ROOT / SCENE, *, square_size=None):
    width, height = (square_size, square_size) if square_size else (960, 896)
    mogwai.resizeFrameBuffer(width, height)
    mogwai.loadScene(str(scene_path))
    graphs = {n: pt_graph(n, square_size or 1024) for n in (0, 3)}
    for graph in graphs.values():
        mogwai.addGraph(graph)
    mogwai.setActiveGraph(graphs[0])
    mogwai.scene.camera.aspectRatio = width / height
    return graphs


if "m" in globals():
    open_skyscraper_pt(m)
