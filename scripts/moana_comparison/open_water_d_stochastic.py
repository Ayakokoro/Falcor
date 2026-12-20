"""Load the instanced Moana island with coverage sampling inside the octrees."""
from pathlib import Path
import runpy


if "m" in globals():
    options = {"m": m}
    for key in ("dunes_scene", "dunes_camera"):
        if key in globals():
            options[key] = globals()[key]
    dunes_manifest = runpy.run_path(
        str(Path(__file__).with_name("open_water_d.py")), init_globals=options
    )["dunes_manifest"]
    ray = m.activeGraph.get_pass("Ray")
    if "stochasticTraversal" not in ray.properties:
        raise RuntimeError("Rebuild the Voxelization plugin with stochastic octree traversal support.")
    ray.set_properties({"stochasticTraversal": True, "stochasticTraversalReference": False})
