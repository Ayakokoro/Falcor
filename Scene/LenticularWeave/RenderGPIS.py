"""Open in Mogwai. Move the camera across the pleats or call weave_view(angle)."""
import math
from pathlib import Path

import falcor as f

# The embedded Mogwai interpreter only needs the packaged fields and Falcor.
HERE = Path(__file__).resolve().parent
SCENE = HERE / "LenticularWeave.pyscene"
FIELD = HERE / "LenticularWeave.gpis"
STRONG = HERE / "LenticularWeaveStrong.gpis"

DISTANCE, SPAN = 20., 1.4
SEED = 37183


def view(camera, angle, aspect=1.6, along=False):
    a = math.radians(angle)
    s, c = math.sin(a), math.cos(a)
    direction = (0, c, s) if along else (s, c, 0)
    camera.position = f.float3(*direction) * DISTANCE
    camera.target = f.float3(0)
    camera.up = f.float3(0, 0, -1)
    camera.frameHeight = 24.
    camera.focalLength = 24 * DISTANCE / SPAN
    camera.aspectRatio = aspect


def setup(graph, *, macro=False, mode=3, dual=True, albedo=True, depth=False, seed=SEED,
          field=FIELD, raw=False):
    options = dict(sdfFile=str(field), seed=seed, weaveMode=mode, weaveDual=dual,
                   sdfPrimaryAlbedo=albedo, sdfPrimaryDistance=depth, sdfGroundEnabled=False,
                   sdfSunEnabled=not albedo, sdfSunDirection=f.float3(0, 1, 0),
                   sdfSunIrradiance=f.float3(4), sdfSunSkyScale=0., sdfDirectOnly=True,
                   useRussianRoulette=False,
                   tabulatedOctree=True, tabulatedOctreeSigma=3., tabulatedOctreeLeafSize=1)
    if macro:
        options.update(phase="lambert", tracking="fixed", maxBounces=0)
    else:
        options.update(latticeSpacingInEll=.5, kernelRadiusInEll=3., sdfBSDF="lambert")
    gp = graph.create_pass("GPIS", "MacrofacetGPISPass" if macro else "LatticeGPISPass", options)
    acc = graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("GPIS.color", "Accumulate.input")
    graph.mark_output("Accumulate.output")
    if raw:
        graph.mark_output("GPIS.color")
    return gp, acc


if "m" in globals():
    m.resizeFrameBuffer(224, 140)
    weave_graphs = {}
    for name in ("Lattice", "Macrofacet"):
        graph = f.RenderGraph("Lenticular Weave / " + name)
        weave_graphs[name] = (graph, *setup(graph, macro=name == "Macrofacet"))
        m.addGraph(graph)
    m.setActiveGraph(weave_graphs["Lattice"][0])
    m.loadScene(str(SCENE))

    def weave_view(degrees, along=False):
        view(m.scene.camera, degrees, along=along)
        for _, _, acc in weave_graphs.values():
            acc.reset()

    def weave_yarn(slope=.85):
        """Switch both resident graphs. The camera and print atlas stay fixed."""
        path = {0.85: FIELD, 2.: STRONG}.get(slope)
        if path is None:
            suffix = str(int(slope)) if float(slope).is_integer() else str(float(slope))
            path = HERE.parents[1] / "build" / "LenticularWeave" / ("yarn-" + suffix) / FIELD.name
        if not path.exists():
            raise FileNotFoundError(f"Run python Scene/LenticularWeave/Generate.py --yarn-slope {slope} first.")
        for _, gp, acc in weave_graphs.values():
            gp.set_properties(dict(sdfFile=str(path), weaveMode=4 if slope > 1. else 3))
            acc.reset()

    weave_view(-45.)
