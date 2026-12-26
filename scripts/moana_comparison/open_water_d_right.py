"""Open the restored island at shot 10. Choose any of the 720 poses via ridge_frame."""
from pathlib import Path
import runpy


if "m" in globals():
    script = Path(__file__).resolve()
    plan = script.parents[2] / "captures/moana-coast-flight/inland/right/camera-plan.json"
    dunes_manifest = runpy.run_path(
        str(script.with_name("open_water_d_restored.py")),
        init_globals={"m": m, "ridge_plan": plan, "ridge_frame": globals().get("ridge_frame", 564)},
    )["dunes_manifest"]
