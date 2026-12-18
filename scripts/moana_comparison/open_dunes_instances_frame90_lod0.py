"""Frame 90 with native lights and only isDunesB vegetation locked to LOD0."""
from pathlib import Path
import runpy

if "m" in globals():
    dunes_manifest = runpy.run_path(str(Path(__file__).with_name("open_dunes_instances.py")),
        init_globals={"m": m, "dunes_scene": "scene-m1-lod0.json", "dunes_camera": "Frame 90"}
    )["dunes_manifest"]
