"""Open in Mogwai to inspect the triangle-leaf tree with the mesh GPIS pass."""
from pathlib import Path
from runpy import run_path

scene_dir = Path(__file__).resolve().parent
make_graph = run_path(str(scene_dir.parents[1] / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]
m.addGraph(make_graph(meshFile=str(scene_dir / "TriangleTree.obj"), clipmapResolution=65, clipmapLevels=5,
                      amplitude=0.0025, correlationLength=0.035))
m.loadScene(str(scene_dir / "TriangleTree.pyscene"))
