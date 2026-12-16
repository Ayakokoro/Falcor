"""Open in Mogwai to compare Iris render graphs. Select the graph from the dropdown."""
import sys
from pathlib import Path
from runpy import run_path

FOLDER=Path(__file__).resolve().parent
ROOT=FOLDER.parents[1]


def scene_graphs(f, create):
    asset=ROOT/"build/CorrelatedLayers/fields/Iris-0.125.gpis"
    if not asset.is_file():
        sys.path.insert(0,str(FOLDER))
        try:
            run_path(str(FOLDER/"Render.py"))["iris"]()
        finally:
            sys.path.remove(str(FOLDER))
    make=run_path(str(ROOT/"scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    common=dict(sdfFile=str(asset),seed=21074351,sdfGroundEnabled=True,
                sdfFixedAlbedo=f.float3(.91,.225,.044),
                sdfGroundHalfExtent=1000.,sdfGroundAlbedo=f.float3(.075,.135,.19),
                sdfSunDirection=f.float3(-.63,.68,.6),sdfSunIrradiance=f.float3(7.5,7.1,6.9),
                sdfSunSkyScale=.30,sdfSunEnabled=True,tabulatedOctree=True,tabulatedOctreeSigma=3.,
                useRussianRoulette=True,russianRouletteStartBounce=3)
    lattice=dict(sdfBSDF="lambert",latticeMode=0,latticeSpacingInEll=.5,kernelRadiusInEll=3.,
                 latticePairCapacity=16)
    a=make(graph=create("Iris - Lattice"),renderer="LatticeGPISPass",**common,**lattice)
    b=make(graph=create("Iris - Macrofacet"),renderer="MacrofacetGPISPass",
           tracking="integral",phase="lambert",maxBounces=20,**common)
    return a,b


if "m" in globals():
    import falcor as f
    m.resizeFrameBuffer(512,512)
    lattice,macro=scene_graphs(f, f.RenderGraph)
    m.addGraph(lattice)
    m.addGraph(macro)
    m.setActiveGraph(lattice)
    m.loadScene(str(FOLDER/"Iris.pyscene"))
elif __name__=="__main__":
    # Smoke-test the same graphs in a windowless testbed.
    from Fields import falcor
    f=falcor()
    app=f.Testbed(width=128,height=128,create_window=False,device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(FOLDER/"Iris.pyscene")
    import numpy as np
    for graph in scene_graphs(f,app.create_render_graph):
        graph.mark_output("Accumulate.output")
        app.render_graph=graph
        app.frame()
        result=graph.get_output("Accumulate.output").to_numpy().reshape(-1,4)
        if not np.isfinite(result).all() or result[:,0].max()<=0.:
            raise ValueError("Invalid preview")
        print("Preview",result[:,:3].mean(axis=0),flush=True)
