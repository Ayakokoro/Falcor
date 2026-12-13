"""Open the 1280 x 540 M1 overview calibrated to one pixel per forest voxel."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("open_hybrid.py")), init_globals={"m": m, "moana_forest": True})
