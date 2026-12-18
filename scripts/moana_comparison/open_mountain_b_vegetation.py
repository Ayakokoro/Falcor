"""Open MountainB alone or the M1 preset with four triangulated surfaces."""
import os
from pathlib import Path
import runpy

folder = Path(__file__).resolve().parent
name = Path(__file__).stem.removeprefix("open_").replace("_", "-")
manifest = folder / f"scene-{name}.json"
if not manifest.is_file():
    root = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    manifest = root / "grids/isMountainBVegetation" / manifest.name

runpy.run_path(str(folder / "open_hybrid.py"), init_globals={
    "m": m, "moana_native": True, "moana_subset": manifest,
})
m.scene.camera = next(c for c in m.scene.cameras if c.name == "M1 - Forest coast 1 to 1")
m.scene.camera.aspectRatio = 1280 / 540
