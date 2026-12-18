"""Open the updated whole island or change cameras within that same graph."""
import os
from pathlib import Path
import runpy

folder = Path(__file__).resolve().parent
if not (folder / "scene-full.json").is_file():
    folder = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes")) / "full-island"
manifest = (folder / "scene-full.json").resolve(strict=True)
before = os.environ.get("MOANA_GRIDS")
try:
    os.environ["MOANA_GRIDS"] = str(folder.parent)
    runpy.run_path(str(folder / "open_hybrid.py"), init_globals={
        "m": m, "moana_native": True, "moana_subset": manifest,
    })
finally:
    if before is None:
        os.environ.pop("MOANA_GRIDS", None)
    else:
        os.environ["MOANA_GRIDS"] = before

view = "M1 - Forest coast 1 to 1" if Path(__file__).stem == "open_full_m1" else "Whole island 27 deg"
m.scene.camera = next(c for c in m.scene.cameras if c.name == view)
m.scene.camera.aspectRatio = 1280 / 540
