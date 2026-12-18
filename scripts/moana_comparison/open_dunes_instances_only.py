"""Open just the instanced DunesB, its triangle terrain and the ocean at M1."""
from pathlib import Path
import runpy

if "m" in globals():
    runpy.run_path(str(Path(__file__).with_name("open_dunes_instances.py")),
                   init_globals={"m": m, "dunes_scene": "scene-dunes.json"})
