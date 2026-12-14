"""Render both Moana direct-light cameras with Lambert voxels in Release Mogwai."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes"))
OUT = REPO / "captures/moana-native-lighting"
STATUS = OUT / "lambert-status.txt"
VIEWS = {"frame90": "Frame 90", "forest": "M1 - Forest coast 1 to 1"}
SPP = 1024


def capture():
    pkg = Path(os.getenv("MOANA_PACKAGES", "C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    sys.path.append(str(pkg))
    dlls = os.add_dll_directory(str(pkg / "numpy.libs"))
    import numpy as np

    m.ui = False
    runpy.run_path(str(ROOT / "hybrid/open_native.py"), init_globals={"m": m})
    graph = m.activeGraph
    graph.markOutput("Average.output")
    ray = graph.get_pass("Ray")
    avg = graph.get_pass("Average")
    names = json.loads((ROOT / "hybrid/native_lights.json").read_text(encoding="utf-8"))
    assert [l.name for l in m.scene.lights if l.active] == names
    assert m.scene.renderSettings.useAnalyticLights and m.scene.renderSettings.useEnvLight
    assert Path(m.scene.envMap.path).name == "islandsunVIS-falcor-world.exr"
    assert ray.properties["lambertDiffuse"]
    print("Lambert voxels enabled", names, flush=True)
    for key, name in VIEWS.items():
        m.scene.camera = next(c for c in m.scene.cameras if c.name == name)
        for _ in range(5):
            renderFrame()
        assert m.scene.camera.name == name and abs(m.scene.camera.aspectRatio - 1280 / 540) < 1e-5
        assert ray.properties["lambertDiffuse"]
        avg.reset()
        for i in range(SPP):
            if i % 32 == 0:
                STATUS.write_text(f"{name} {i}/{SPP}")
            renderFrame()
        frame = graph.get_output("Average.output")
        assert (frame.width, frame.height) == (1280, 540)
        pixels = frame.to_numpy().reshape(540, 1280, 4)[:, :, :3].copy()
        assert np.isfinite(pixels).all() and np.ptp(pixels) > 0.01
        np.save(OUT / f"{key}-lambert-{SPP}.npy", pixels)
        print(name, SPP, pixels.mean(axis=(0, 1)), flush=True)


def export():
    import numpy as np
    import OpenEXR
    from native_reference import preview, publish_comparison

    for key, camera in VIEWS.items():
        path = OUT / f"{key}-lambert-{SPP}.exr"
        rgb = np.load(path.with_suffix(".npy"))
        header = dict(compression=OpenEXR.ZIP_COMPRESSION, software="Falcor Mogwai",
                      samplesPerPixel=SPP, comments=f"{camera} / Lambert voxels / direct / linear RGB")
        OpenEXR.File(header, {"RGB": rgb}).write(str(path))
        if not np.array_equal(rgb, OpenEXR.File(str(path)).channels()["RGB"].pixels):
            raise ValueError(f"EXR round-trip failed for {key}")
        preview(path, SPP)
    publish_comparison()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    STATUS.write_text("Loading island")
    log = OUT / "lambert-stdout.log"
    with log.open("wb") as stream:
        result = subprocess.run([REPO / "build/windows-ninja-msvc/bin/Release/Mogwai.exe",
                                 "--headless", "--script", Path(__file__).resolve(),
                                 "--logfile", OUT / "lambert-mogwai.log"], cwd=REPO,
                                env=dict(os.environ, FALCOR_DEVMODE="0"),
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or STATUS.read_text(encoding="utf-8") != "captured":
        raise RuntimeError(f"Mogwai exit {result.returncode}, see {log} and {STATUS}")
    text = log.read_text(errors="replace")
    if "Loaded 19 voxel prototypes and 19 instances." not in text or "Ocean mesh: 15592264" not in text:
        raise RuntimeError("Incomplete island, check the Mogwai log")
    export()
    STATUS.write_text("complete")


if "m" in globals():
    try:
        capture()
        STATUS.write_text("captured")
    except BaseException:
        STATUS.write_text(traceback.format_exc(), encoding="utf-8")
    exit()
elif __name__ == "__main__":
    run()
