"""Run Import.py once, then open in Mogwai or use the Falcor Python interpreter."""
from pathlib import Path
from runpy import run_path


if "m" in globals() or __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    render = run_path(str(root / "Scene/TungstenGPIS/RenderScene.py"))["render"]
    render(root / "build/ReCacheCloud", globals().get("m"), resolution=(1024, 512), default_renderer="recache",
           sun_direction=(0, 1, 0), sun_irradiance=(0.,)*3, ground_albedo=(0.,)*3, ground_half_extent=1.)
