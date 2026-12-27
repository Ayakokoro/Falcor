"""Open in Mogwai or run from the Falcor Python environment to trace the shared 3D field."""
from pathlib import Path
from runpy import run_path


if "m" in globals() or __name__ == "__main__":
    render_dragon = run_path(str(Path(__file__).resolve().with_name("RenderGPIS.py")))["render_dragon"]
    render_dragon(globals().get("m"), default_renderer="recache")
