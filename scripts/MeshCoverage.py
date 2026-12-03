from falcor import *


def render_graph_MeshCoverage():
    graph = RenderGraph("MeshCoverage")
    sample_count = 64

    # Match the opaque triangle geometry used by the voxel bake.
    graph.addPass(createPass("VBufferRT", {
        "samplePattern": "Stratified",
        "sampleCount": sample_count,
        "useAlphaTest": False,
        "useDOF": False,
    }), "VBufferRT")

    # Replicate the binary mask to RGB so both the viewport and EXR show grayscale.
    graph.addPass(createPass("ColorMapPass", {
        "colorMap": "Grey",
        "channel": 0,
        "autoRange": False,
        "minValue": 0.0,
        "maxValue": 1.0,
    }), "Grayscale")
    graph.addPass(createPass("AccumulatePass", {
        "enabled": True,
        "precisionMode": "Single",
        "maxFrameCount": sample_count,
    }), "AccumulatePass")

    graph.addEdge("VBufferRT.mask", "Grayscale.input")
    graph.addEdge("Grayscale.output", "AccumulatePass.input")
    graph.markOutput("AccumulatePass.output")
    return graph


MeshCoverage = render_graph_MeshCoverage()
if "m" in globals():
    m.addGraph(MeshCoverage)
