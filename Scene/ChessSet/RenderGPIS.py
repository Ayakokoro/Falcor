"""Chess set from Tungsten. Open this script in Mogwai or run with --help."""

from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
PAIR_CAPACITY = 64
if "m" in globals() or __name__ == "__main__":
    render = run_path(str(HERE.parent / "TungstenGPIS" / "RenderScene.py"))["render"]
    render(
        HERE, globals().get("m"), resolution=(1024, 512),
        pair_capacity=PAIR_CAPACITY,
        sun_direction=(-0.12, 1, 0.17), sun_irradiance=(1.57, 1.57, 1.57),
        ground_albedo=(0.235, 0.179, 0.113), ground_half_extent=6.00,
    )

