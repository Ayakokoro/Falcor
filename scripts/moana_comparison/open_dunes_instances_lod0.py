"""Open M1 with only the instanced isDunesB vegetation locked to LOD0."""
from pathlib import Path
import runpy

if "m" in globals():
    runpy.run_path(str(Path(__file__).with_name("open_dunes_instances.py")),
                   init_globals={"m": m, "dunes_scene": "scene-m1-lod0.json"})
