"""Open the instanced DunesB bake in a fresh Mogwai window at M1.

The full views use the latest available island manifest.
Use open_dunes_instances_only.py to inspect DunesB alone or
open_dunes_instances_lod0.py for the full view with DunesB at the finest LOD.
The two open_dunes_instances_frame90 scripts use the original shot camera.
"""
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BAKE = Path("resource/comparison_bakes/Moana/isDunesB-instances")
SPLIT = BAKE.parent / "isDunesA-split"
PLANTS = BAKE.parent / "plant-instances"
MOUNTAINS = BAKE.parent / "mountain-instances"
M1 = "M1 - Forest coast 1 to 1"


def scene_path():
    selected = Path(globals().get("dunes_scene", os.getenv("MOANA_DUNES_SCENE", "scene-m1.json")))
    if selected.is_absolute():
        return selected.resolve(strict=True)
    # Also support a copy of this script deployed under bin/Release/scripts.
    for folder in (MOUNTAINS, PLANTS, SPLIT, BAKE):
        for parent in HERE.parents:
            candidate = parent / folder / selected
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"Cannot find {selected} in the Moana bakes above {HERE}")


def open_dunes_instances(mogwai):
    manifest = scene_path()
    root = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
    previous = os.environ.get("MOANA_PBRT")
    # The installed native.pyscene still defaults to the original E: location.
    assets = Path(previous) if previous else root / "island/island/pbrt-v4"
    if not (assets / "island.pbrt").is_file():
        assets = root / "island/island/pbrt-v4"
    if not (assets / "island.pbrt").is_file():
        raise FileNotFoundError(f"Set MOANA_PBRT to the folder containing island.pbrt. Checked {assets}")
    try:
        os.environ["MOANA_PBRT"] = str(assets.resolve())
        runpy.run_path(str(HERE / "open_hybrid.py"), init_globals={
            "m": mogwai, "moana_native": True, "moana_subset": manifest, "moana_spp": 512,
        })
    finally:
        if previous is None:
            os.environ.pop("MOANA_PBRT", None)
        else:
            os.environ["MOANA_PBRT"] = previous
    camera_name = globals().get("dunes_camera", M1)
    mogwai.scene.camera = next(c for c in mogwai.scene.cameras if c.name == camera_name)
    mogwai.scene.camera.aspectRatio = 1280 / 540
    return manifest


if "m" in globals():
    dunes_manifest = open_dunes_instances(m)
