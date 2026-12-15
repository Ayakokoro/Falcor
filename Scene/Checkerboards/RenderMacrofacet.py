"""Open the fitted Checkerboards VDB in Mogwai with Lambert macrofacet scattering."""
from pathlib import Path
from runpy import run_path

if "m" in globals():
    run_path(str(Path(__file__).with_name("RenderGPIS.py")))["open_scene"](m, macro_steps=16)
