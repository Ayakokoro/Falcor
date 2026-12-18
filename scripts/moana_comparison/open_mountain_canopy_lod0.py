"""Full island in Frame 90. Only the shared mountain canopy is held at LOD0."""
from pathlib import Path
import runpy

if "m" in globals():
    dunes_manifest = runpy.run_path(
        str(Path(__file__).with_name("open_dunes_instances.py")),
        init_globals={"m": m, "dunes_scene": "scene-fern-instances-canopy0.json", "dunes_camera": "Frame 90"},
    )["dunes_manifest"]
