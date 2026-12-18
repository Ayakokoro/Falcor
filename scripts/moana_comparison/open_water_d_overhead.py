"""Look straight down at the shore with the same sampling scale as M1."""
from pathlib import Path
import runpy

from falcor import float3


if "m" in globals():
    options = {"m": m}
    if "dunes_scene" in globals():
        options["dunes_scene"] = dunes_scene
    dunes_manifest = runpy.run_path(
        str(Path(__file__).with_name("open_water_d.py")), init_globals=options
    )["dunes_manifest"]
    camera = m.scene.camera
    camera.up = float3(0.743, 0, -0.669)
    camera.position = float3(3800, 435000, 2050)
    camera.target = float3(3800, 0, 2050)
