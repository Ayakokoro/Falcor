"""Mogwai entry point for the 1280 x 540 pixel-matched aerial cameras."""
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name("open_hybrid.py")), init_globals={"m": m, "moana_wide": True})
