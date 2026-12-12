"""Dragon from Tungsten. Open this script in Mogwai or run with --help."""

from pathlib import Path
from runpy import run_path


HERE = Path(__file__).resolve().parent
PAIR_CAPACITY = 64
LATTICE_BASE_ELL = (1.0, 0.0)  # One field


def render_dragon(mogwai, default_renderer=None):
    render = run_path(str(HERE.parent / "TungstenGPIS" / "RenderScene.py"))["render"]
    return render(
        HERE, mogwai, resolution=(1024, 512), default_renderer=default_renderer,
        pair_capacity=PAIR_CAPACITY, lattice_base_ell=LATTICE_BASE_ELL,
        sun_direction=(0, 1, 0), sun_irradiance=(4.51, 4.51, 4.51),
        ground_albedo=(0.2, 0.2, 0.2), ground_half_extent=10.00,
    )


if "m" in globals() or __name__ == "__main__":
    set_lattice_mode = render_dragon(globals().get("m"))

