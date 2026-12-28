"""Open in Mogwai to compare Iris render graphs. Select the graph from the dropdown."""
import sys
from pathlib import Path
from runpy import run_path

FOLDER=Path(__file__).resolve().parent
ROOT=FOLDER.parents[1]


def scene_graphs(f, create):
    fields=ROOT/"build/CorrelatedLayers/fields"
    asset=fields/"Iris-0.125.gpis"
    varying=fields/"Iris-varying-4-16.gpis"
    if not asset.is_file() or not varying.is_file():
        sys.path.insert(0,str(FOLDER))
        try:
            iris=run_path(str(FOLDER/"Render.py"))["iris"]
            if not asset.is_file():
                asset=iris()
            if not varying.is_file():
                varying=iris(gap=.25,varying=True)
        finally:
            sys.path.remove(str(FOLDER))
    make=run_path(str(ROOT/"scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    lighting=dict(sdfFile=str(asset),seed=21074351,sdfGroundEnabled=True,
                sdfGroundHalfExtent=1000.,sdfGroundAlbedo=f.float3(.075,.135,.19),
                sdfSunDirection=f.float3(-.63,.68,.6),sdfSunIrradiance=f.float3(7.5,7.1,6.9),
                sdfSunSkyScale=.30,sdfSunEnabled=True)
    common=dict(**lighting,sdfFixedAlbedo=f.float3(.91,.225,.044),tabulatedOctree=True,tabulatedOctreeSigma=3.,
                useRussianRoulette=True,russianRouletteStartBounce=3)
    lattice=dict(sdfBSDF="lambert",latticeMode=0,latticeSpacingInEll=.5,kernelRadiusInEll=3.,
                 latticePairCapacity=16)
    a=make(graph=create("Iris - Lattice"),renderer="LatticeGPISPass",**common,**lattice)
    b=make(graph=create("Iris - Macrofacet"),renderer="MacrofacetGPISPass",
           tracking="integral",phase="lambert",maxBounces=20,**common)
    # Global FCC uses the asset's own albedo and matches ValidateFCC.py --lit.
    def fcc(mode, path=asset, suffix="", sparse=False):
        label = "Sparse" if sparse else mode.title()
        tiles = dict(fccSparse=True, fccTileSize=4, band=3.) if sparse else {}
        return make(graph=create("Iris - FCC " + label + suffix),renderer="ReCacheGPISPass",
                    **dict(lighting,sdfFile=str(path)), fccMode=mode, fccFilter="gaussian", maxScatters=2,
                    sdfBSDF="lambert", useNEE=False, useMIS=False, sdfUseSceneEnvMap=False, **tiles)
    suffix = " - Varying 4d to 16d"
    return (a,b,fcc("cached"),fcc("direct"),fcc("cached",varying,suffix),
            fcc("cached",varying,suffix,sparse=True))


if "m" in globals():
    import falcor as f
    m.resizeFrameBuffer(512,512)
    graphs=scene_graphs(f, f.RenderGraph)
    for graph in graphs:
        m.addGraph(graph)
    m.setActiveGraph(graphs[0])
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
