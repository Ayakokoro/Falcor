"""Show the hybrid isDunesA alone with the ocean from Frame 90."""
from pathlib import Path
import runpy

if "m" in globals():
    dunes_manifest = runpy.run_path(
        str(Path(__file__).with_name("open_dunes_instances.py")),
        init_globals={"m": m, "dunes_scene": "scene-dunes-a.json", "dunes_camera": "Frame 90"},
    )["dunes_manifest"]
