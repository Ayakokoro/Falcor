"""Coffee mug from Tungsten. Open this script in Mogwai or run with --help."""

from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
PAIR_CAPACITY = 16
LATTICE_BASE_ELL = (0.025, 0.0)  # Cup and steam share one field
if "m" in globals() or __name__ == "__main__":
    render = run_path(str(HERE.parent / "TungstenGPIS" / "RenderScene.py"))["render"]
    set_lattice_mode = render(
        HERE, globals().get("m"), resolution=(768, 1024),
        pair_capacity=PAIR_CAPACITY, lattice_base_ell=LATTICE_BASE_ELL,
        sun_direction=(0, 1, 0.035), sun_irradiance=(3.68, 3.07, 2.3),
        ground_albedo=(0.69, 0.63, 0.55), ground_half_extent=10.00,
    )

