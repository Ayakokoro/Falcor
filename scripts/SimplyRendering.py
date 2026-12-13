from falcor import RenderGraph, createPass

def render_graph_Pass(voxel_scene=None):
    g = RenderGraph("Voxelization")

    ray_options = {"drawMode": 0, "showEnvironmentBackground": True}
    if voxel_scene is not None:
        ray_options["voxelScene"] = str(voxel_scene)
    marching_pass = createPass("RayMarchingPass", ray_options)
    viewport_pass = createPass("RenderToViewportPass")
    accumulate_pass = createPass("AccumulatePass", {"enabled": True, "precisionMode": "Single",'maxFrameCount': 1024})
    ToneMapper = createPass("ToneMapper", {'autoExposure': False, 'exposureCompensation': 0.0})

    g.addPass(marching_pass,"RayMarchingPass")
    g.addPass(viewport_pass,"RenderToViewportPass")
    g.addPass(accumulate_pass,"AccumulatePass")
    g.addPass(ToneMapper, "ToneMapper")

    g.addEdge("RayMarchingPass.color","RenderToViewportPass.input")
    g.addEdge("RenderToViewportPass.output","AccumulatePass.input")
    g.addEdge("AccumulatePass.output", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")

    return g

Graph = render_graph_Pass()
try:
    m.addGraph(Graph)
    m.setActiveGraph(Graph)
except NameError:
    pass
