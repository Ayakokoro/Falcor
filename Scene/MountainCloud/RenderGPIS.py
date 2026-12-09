"""Open in Mogwai to trace a single spatially varying GPIS.

Each clipmap node samples Ridge.obj and CloudBand.vdb in world space.
The stored mean, amplitude and correlation length vary across the hillside
and cloud band. A ray samples one random field through the transition.
fieldBlendWidth sets the width of the transition in mean-field units (world
distance). cloudDensityTranslation moves the band, and cloudExtinctionScale
controls its density-to-mean conversion.
Enable GPIS > Show clipmap voxels to inspect the cells around the mountain
and cloud surfaces, or pass visualizeClipmap=True below. Brown cells have
mountain parameters and blue cells have cloud parameters. The cell size
follows the active clipmap level.
"""
from pathlib import Path
from runpy import run_path

from falcor import float3


scene_dir = Path(__file__).resolve().parent
make_graph = run_path(str(scene_dir.parents[1] / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]

graph = make_graph(
    meshFile=str(scene_dir / "Ridge.obj"),
    kernelMode="spatial",
    fieldBlendWidth=0.04,
    clipmapResolution=65,
    clipmapLevels=6,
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
