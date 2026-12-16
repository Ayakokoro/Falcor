"""Open in Mogwai to trace a single spatially varying GPIS.

Each clipmap node samples Ridge.obj and CloudBand.vdb in world space.
The stored mean, amplitude and correlation length vary across the hillside
and cloud band. A ray samples one random field through the transition.
fieldBlendWidth sets the width of the transition in mean-field units (world
distance). cloudDensityTranslation moves the band, and cloudExtinctionScale
controls its density-to-mean conversion.
fieldBandSigma=3 enables a shared sparse octree over the active clipmap.
Rays skip entire same-sign regions and resolve candidate regions against
the GPIS. This approximation can miss rare crossings. Set the width to 0
to disable octree skipping for a reference render.
Set latticeNodeSigma=6 to use the field value at each tested face and
the active clipmap's octree bounds for statistical cross-cell jumps.
Russian roulette starts after three scattering events. Set useRussianRoulette
to False to compare against the fixed-depth path tracer.
clipmapUpdateBudgetMs is the CPU sampling budget per frame. A 9x9x9 preview
covers the scene at startup, and each finer grid appears once its upload is
complete. Set the budget to 0 for an immediate full-quality frame.
Enable GPIS > Show clipmap voxels to inspect the cells around the mountain
and cloud surfaces, or pass visualizeClipmap=True below. Brown cells have
mountain parameters and blue cells have cloud parameters. The cell size
follows the active clipmap level. The view uses fieldBandSigma when enabled
and a two-sigma band when disabled.
"""
from pathlib import Path
from runpy import run_path

from falcor import float3


scene_dir = Path(__file__).resolve().parent
make_graph = run_path(str(scene_dir.parents[1] / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]

graph = make_graph(
    meshFile=str(scene_dir / "Ridge.obj"),
    kernelMode="spatial",
    useRussianRoulette=True,
    russianRouletteStartBounce=3,
    fieldBlendWidth=0.04,
    fieldBandSigma=3.0,
    latticeNodeSigma=0.0,
    clipmapResolution=65,
    clipmapLevels=6,
    clipmapUpdateBudgetMs=2.0,
    correlationLength=0.055,
    amplitude=0.004,
    cloudEnabled=True,
    cloudDensityFile=str(scene_dir / "CloudBand.vdb"),
    cloudDensityGrid="density",
    cloudCorrelationLength=0.045,
    cloudAmplitude=0.095,
    cloudExtinctionScale=3.5,
    cloudColor=float3(0.95, 0.97, 0.99),
)
m.addGraph(graph)
m.setActiveGraph(graph)
m.loadScene(str(scene_dir / "MountainCloud.pyscene"))
