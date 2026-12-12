"""Dragon from Tungsten. Open this script in Mogwai or run with --help."""

from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
PAIR_CAPACITY = 64
if "m" in globals() or __name__ == "__main__":
    render = run_path(str(HERE.parent / "TungstenGPIS" / "RenderScene.py"))["render"]
    render(
        HERE, globals().get("m"), resolution=(1024, 512),
        pair_capacity=PAIR_CAPACITY,
        sun_direction=(0, 1, 0), sun_irradiance=(4.51, 4.51, 4.51),
        ground_albedo=(0.2, 0.2, 0.2), ground_half_extent=10.00,
    )

