"""Statue from Tungsten. Open this script in Mogwai or run with --help."""

from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
PAIR_CAPACITY = 32
if "m" in globals() or __name__ == "__main__":
    render = run_path(str(HERE.parent / "TungstenGPIS" / "RenderScene.py"))["render"]
    render(
        HERE, globals().get("m"), resolution=(1024, 512),
        pair_capacity=PAIR_CAPACITY,
        sun_direction=(-0.1, -0.044, 1), sun_irradiance=(3.22, 1.23, 2.61),
        ground_albedo=(0.5, 0.5, 0.5), ground_half_extent=2.51,
    )

