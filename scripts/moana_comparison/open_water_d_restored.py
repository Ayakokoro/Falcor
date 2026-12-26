"""Open the restored whole island at the inland shot. Set ridge_frame to another frame if desired."""
import json
from pathlib import Path
import runpy


def set_pose(camera, pose):
    from falcor import float3

    camera.position = float3(*pose["position"])
    camera.target = float3(*pose["target"])
    camera.up = float3(*pose["up"])
    camera.aspectRatio = 1280 / 540
    camera.farPlane = pose["farPlane"]
    camera.nearPlane = pose["nearPlane"]
    camera.frameHeight = pose["frameHeight"]
    camera.focalLength = pose["focalLength"]
    camera.apertureRadius = 0.0


if "m" in globals():
    script = Path(__file__).resolve()
    default_plan = script.parents[2] / "captures/moana-coast-flight/inland/camera-plan.json"
    plan = Path(globals().get("ridge_plan", default_plan))
    pose = json.loads(plan.read_bytes())["frames"][globals().get("ridge_frame", 396)]
    dunes_manifest = runpy.run_path(
        str(script.with_name("open_water_d_stochastic.py")),
        init_globals={
            "m": m,
            "dunes_camera": "Frame 90",
            "dunes_scene": globals().get("dunes_scene", "scene-fern-instances-restored.json"),
        },
    )["dunes_manifest"]
    set_pose(m.scene.camera, pose)
