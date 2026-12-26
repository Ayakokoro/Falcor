"""Open the right-pan flight with the Mountain B lowland color correction."""
from pathlib import Path
import runpy


if "m" in globals():
    dunes_manifest = runpy.run_path(
        str(Path(__file__).with_name("open_water_d_right.py")),
        init_globals={"m": m, "ridge_frame": globals().get("ridge_frame", 564)},
    )["dunes_manifest"]
    ray = m.activeGraph.get_pass("Ray")
    if "terrainBlendOffset" not in ray.properties:
        raise RuntimeError("Rebuild the Voxelization plugin to enable terrain height blending.")
    # The original Y = 100..1000 blend moves uphill by 600 scene units.
    ray.set_properties({"terrainHeightBlend": True, "terrainBlendOffset": float(globals().get("terrain_blend_offset", 600.0))})
