"""Open the M1 view with isMountainA vegetation, triangle terrain and ocean."""
import os
from pathlib import Path
import runpy

folder = Path(__file__).resolve().parent
manifest = folder / "scene-mountain-vegetation.json"
if not manifest.is_file():
    root = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    manifest = root / "grids/isMountainAVegetation" / manifest.name

runpy.run_path(str(folder / "open_hybrid.py"), init_globals={
    "m": m, "moana_native": True, "moana_subset": manifest,
})
m.scene.camera = next(c for c in m.scene.cameras if c.name == "M1 - Forest coast 1 to 1")
m.scene.camera.aspectRatio = 1280 / 540
