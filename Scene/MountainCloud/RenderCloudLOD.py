"""Open in Mogwai after running CloudGPISBake. Select Cloud LOD in GPIS
or call set_cloud_lod("fine"), "point", "average", "isotropic", "directional",
"calibrated" or "averageCalibrated". The last two require transmission samples.
"""

import json
from pathlib import Path
from runpy import run_path

from falcor import float3


scene_dir = Path(__file__).resolve().parent
root = scene_dir.parents[1]
asset = root / "build/cloud-lod/CloudBand-512-64.vdb"


def set_cloud_lod(level):
    m.getGraph("LatticeGPIS").get_pass("GPIS").set_properties({"cloudLOD": level})


if "m" in globals():
    make_graph = run_path(str(root / "scripts/LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    bake_info = json.loads(asset.with_suffix(".json").read_text(encoding="utf-8"))
    graph = make_graph(
        cloudLODFile=str(asset),
        cloudLOD="calibrated" if bake_info.get("transmission_samples", 0) else "directional",
        cloudColor=float3(.95, .97, .99),
        useRussianRoulette=True,
        russianRouletteStartBounce=3,
        sdfSunEnabled=True,
        sdfSunDirection=float3(-.72, .82, .46),
        sdfSunIrradiance=float3(6.8, 6.1, 5.),
        sdfSunSkyScale=.22,
    )
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(scene_dir / "MountainCloud.pyscene"))
    m.scene.camera.position = float3(1.8, 7.3, 11.5)
    m.scene.camera.target = float3(-.14, 1.04, .02)
    m.scene.camera.focalLength = 48.
