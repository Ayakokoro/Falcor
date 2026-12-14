"""Open the whole island with Moana's original sky and selected PBRT quad lights."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("open_hybrid.py")),
               init_globals={"m": m, "moana_native": True})
