"""Measure nested 1-512 spp prefixes of three full-island Frame 90 runs.

Run from the repository root with python -B scripts/moana_comparison/frame90_equal_falcor.py.
The sNNN names pair trials with PBRT. Falcor seeds its RNG from the pixel and
the RayMarchingPass frame index, which keeps advancing across Average.reset().
"""
import json
import math
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "captures/moana-frame90-equal"
OUT = BASE / ("falcor-recheck" if os.getenv("FRAME90_FALCOR_RECHECK") == "1" else "falcor")
STATUS = OUT / "status.txt"
MOGWAI = ROOT / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
RUNS = (0, 38579, 62851)
SPPS = tuple(2**n for n in range(10))
WARMUP = 16
CAMERA = "Frame 90"


def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sync_texture(graph):
    # Mogwai does not expose its Device.wait to Python. Keep a 1-pixel
    # texture from the first warm-up frame, then remove the temporary pass.
    # Its synchronous read waits on the same render queue. The measured
    # graph does no extra work and the full image readback is outside timing.
    from falcor import createPass

    graph.addPass(createPass("ToneMapper", {
        "outputSize": "Fixed", "fixedOutputSize": [1, 1], "outputFormat": "RGBA32Float",
        "useSceneMetadata": False, "autoExposure": False, "operator": "Linear",
    }), "Sync")
    graph.addEdge("Average.output", "Sync.src")
    graph.markOutput("Sync.dst")
    renderFrame()
    pixel = graph.get_output("Sync.dst")
    if (pixel.width, pixel.height) != (1, 1):
        raise RuntimeError("Failed to allocate the single-pixel queue fence")
    pixel.to_numpy()
    graph.remove_pass("Sync")
    return pixel


def capture():
    pkg = Path(os.getenv("MOANA_PACKAGES", "C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    sys.path.append(str(pkg))
    dlls = os.add_dll_directory(str(pkg / "numpy.libs"))
    import numpy as np

    m.ui = False
    manifest = runpy.run_path(str(HERE / "open_water_d_stochastic.py"), init_globals={
        "m": m, "dunes_camera": CAMERA, "dunes_scene": "scene-fern-instances.json",
    })["dunes_manifest"]
    graph = m.activeGraph
    graph.markOutput("Average.output")
    ray, avg = graph.get_pass("Ray"), graph.get_pass("Average")
    options = dict(waterD=True, waterDistance=100., forcedLOD=-1, lodSwitchThreshold=math.sqrt(2),
                   stochasticTraversal=True, stochasticTraversalReference=False,
                   internalVisibilityMode=1, lambertDiffuse=True, terrainHeightBlend=False)
    ray.set_properties(options)
    pixel = sync_texture(graph)
    for _ in range(WARMUP - 1):
        renderFrame()
    pixel.to_numpy()
    actual = ray.properties
    for key, value in options.items():
        if not math.isclose(actual[key], value, abs_tol=1.e-6):
            raise RuntimeError(f"Unexpected {key}: {actual[key]}")
    if not avg.enabled or avg.properties["maxFrameCount"] != SPPS[-1]:
        raise RuntimeError("Expected 512-frame accumulation")
    cam = m.scene.camera
    lights = [light.name for light in m.scene.lights if light.active]
    settings = m.scene.renderSettings
    if not (cam.name == CAMERA and abs(cam.aspectRatio - 1280/540) < 1.e-5
            and abs(cam.frameHeight - 18.) < 1.e-4 and abs(cam.focalLength - 30.7349186) < 1.e-4
            and cam.apertureRadius == 0.):
        raise RuntimeError("Unexpected Frame 90 pinhole camera settings")
    if not (settings.useAnalyticLights and settings.useEnvLight and not settings.useEmissiveLights
            and lights == json.loads((HERE / "native_lights.json").read_text(encoding="utf-8"))
            and Path(m.scene.envMap.path).name == "islandsunVIS-falcor-world.exr"):
        raise RuntimeError("Unexpected Moana lighting")
    frame = graph.get_output("Average.output")
    if (frame.width, frame.height) != (1280, 540):
        raise RuntimeError("Unexpected output size")
    def xyz(v):
        return [v.x, v.y, v.z]

    meta = dict(camera=CAMERA, resolution=[1280, 540], manifest=str(manifest), lights=lights,
                options={k: actual[k] for k in options}, maxBounce=0, warmup=WARMUP,
                position=xyz(cam.position), target=xyz(cam.target), up=xyz(cam.up),
                focalLength=cam.focalLength, frameHeight=cam.frameHeight,
                timing="Cumulative wall seconds, synchronized at each prefix using a 1x1 GPU read. "
                       "Excludes warm-up, full-image readback and file I/O.")
    save_json(OUT / "settings.json", meta)
    for index, run in enumerate(RUNS):
        folder = OUT / f"s{run}"
        folder.mkdir(exist_ok=True)
        first = WARMUP + index * SPPS[-1]
        avg.reset()
        elapsed, done = 0., 0
        for spp in SPPS:
            STATUS.write_text(f"Run {index+1}/3, rendering {spp} spp")
            start = perf_counter()
            for _ in range(spp - done):
                renderFrame()
            pixel.to_numpy()
            elapsed += perf_counter() - start
            rgb = frame.to_numpy().reshape(540, 1280, 4)[:, :, :3].copy()
            if not np.isfinite(rgb).all() or np.ptp(rgb) < .01:
                raise RuntimeError(f"Invalid RGB for run {run}, {spp} spp")
            if index and np.array_equal(rgb, np.load(OUT / "s0" / f"{spp}.npy")):
                raise RuntimeError(f"Repeated RNG sequence at run {run}, {spp} spp")
            tmp = folder / f"{spp}.tmp.npy"
            np.save(tmp, rgb)
            tmp.replace(folder / f"{spp}.npy")
            save_json(folder / f"{spp}.json", dict(run=run, spp=spp, seconds=elapsed,
                      first_frame=first, last_frame=first+spp-1, mean_rgb=rgb.mean((0, 1), dtype=np.float64).tolist()))
            print(f"Run {run}: {spp} spp in {elapsed:.6f} s", flush=True)
            done = spp


def launch():
    import ctypes
    import subprocess

    ctypes.windll.kernel32.SetErrorMode(0x8003)
    OUT.mkdir(exist_ok=True, parents=True)
    STATUS.write_text("Loading full island")
    log = OUT / "stdout.log"
    cmd = [MOGWAI, "--headless", "--width", "1280", "--height", "540",
           "--script", Path(__file__).resolve(), "--logfile", OUT / "mogwai.log"]
    with log.open("wb") as stream:
        result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW,
                                env=dict(os.environ, FALCOR_DEVMODE="0", MOANA_WATER_DISTANCE="100"))
    status = STATUS.read_text(encoding="utf-8")
    if result.returncode or status != "captured":
        raise RuntimeError(f"Mogwai exited {result.returncode}: {status}, see {log}")
    text = log.read_text(errors="replace")
    for token in ("Loaded 80 voxel prototypes and 1138740 instances.", "Water D", "Coast mesh:"):
        if token not in text:
            STATUS.write_text(f"Missing {token} in {log}")
            raise RuntimeError(STATUS.read_text())
    STATUS.write_text("complete")
    print(f"Verified {len(RUNS)*len(SPPS)} Frame 90 captures in {OUT}")


if "m" in globals():
    try:
        capture()
        STATUS.write_text("captured")
    except BaseException:
        STATUS.write_text(traceback.format_exc(), encoding="utf-8")
        print(traceback.format_exc(), flush=True)
    exit()
elif __name__ == "__main__":
    launch()
