"""Open the whole instanced island at M1 with the D ocean material in Mogwai."""
import os
from pathlib import Path
import runpy


def open_water_d(mogwai):
    options = {
        "m": mogwai,
        "dunes_scene": globals().get("dunes_scene", "scene-fern-instances.json"),
        "dunes_camera": globals().get("dunes_camera", "M1 - Forest coast 1 to 1"),
    }
    manifest = runpy.run_path(
        str(Path(__file__).with_name("open_dunes_instances.py")), init_globals=options
    )["dunes_manifest"]
    ray = mogwai.activeGraph.get_pass("Ray")
    if "waterD" not in ray.properties:
        raise RuntimeError("Rebuild the Voxelization plugin with Moana water D support.")
    settings = {"waterD": True}
    if "MOANA_WATER_DISTANCE" in os.environ:
        settings["waterDistance"] = float(os.environ["MOANA_WATER_DISTANCE"])
    ray.set_properties(settings)
    return manifest


if "m" in globals():
    dunes_manifest = open_water_d(m)
