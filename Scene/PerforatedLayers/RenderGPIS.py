"""Open in Mogwai. Select geometry and material independently in the console:

    set_geometry_lod("auto")  # or "fine", "meanOnly", "filtered"
    set_material_mode("coupled")  # or "mean", "legacy"

The scene camera at 192 x 192 projects a fine cell to about one pixel. The
geometry uses 168 then 85 nodes per axis; by default material uses one cell per
geometry interval (167 then 84 cells per axis).
"""

from pathlib import Path
from runpy import run_path

import falcor


scene_dir = Path(__file__).resolve().parent
repo = scene_dir.parents[1]


def set_material_mode(mode):
    m.getGraph("LatticeGPIS").get_pass("GPIS").set_properties({"sdfMaterialMode": mode})


def set_geometry_lod(level):
    m.getGraph("LatticeGPIS").get_pass("GPIS").set_properties({"sdfLOD": level})


if "m" in globals():
    mesh = scene_dir / "PerforatedLayers.obj"
    asset = repo / "build" / "material-layers" / "perforated-lod-preview.vdb"
    sources = (mesh, mesh.with_suffix(".mtl"), scene_dir / "Albedo.png", Path(__file__))
    if not asset.exists() or asset.stat().st_mtime < max(source.stat().st_mtime for source in sources):
        asset.parent.mkdir(parents=True, exist_ok=True)
        falcor.bake_mesh_sdf(str(mesh), str(asset), 168, material=True, samples_per_cell=64,
                            fit_lod=True, fine_amplitude=.002, fine_correlation_length=.045)
    make_graph = run_path(str(repo / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    graph = make_graph(sdfFile=str(asset), sdfLOD="auto", sdfMaterialMode="coupled", sdfPrimaryAlbedo=True)
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(scene_dir / "PerforatedLayers.pyscene"))
