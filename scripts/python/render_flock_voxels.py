"""Headless Mogwai capture. Set FLOCK_OUTPUT to the desired linear RGB .npy path.

The companion -display.npy stores ACES-mapped sRGB bytes. The .json sidecar
tracks progress and records camera, lighting, timing and completed sample count.
FLOCK_SPP defaults to 64, FLOCK_HEIGHT to 1080. See open_flock_voxels.py for
the voxel manifest and lighting overrides. Set FLOCK_RENDERER=pt to render
the matching PathTracer reference from the full GLB.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RENDERER = os.getenv("FLOCK_RENDERER", "voxels")
if RENDERER not in ("voxels", "pt"):
    raise ValueError("FLOCK_RENDERER must be voxels or pt")
default_name = "flock-pt" if RENDERER == "pt" else "flock"
OUTPUT = ROOT / os.getenv("FLOCK_OUTPUT", f"captures/flock-100m/{default_name}.npy")
if OUTPUT.suffix.lower() != ".npy":
    OUTPUT = OUTPUT.with_name(OUTPUT.name + ".npy")
DISPLAY = OUTPUT.with_name(OUTPUT.stem + "-display.npy")
STATUS = OUTPUT.with_suffix(".json")
MANIFEST = (ROOT / os.getenv("FLOCK_SCENE", "resource/comparison_bakes/Flock-100M/scene.json")).resolve()
if STATUS.resolve() == MANIFEST:
    raise ValueError("FLOCK_OUTPUT would overwrite the voxel scene manifest")


def status(state, **data):
    tmp = STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(state=state, **data), indent=2), encoding="utf-8")
    tmp.replace(STATUS)


def xyz(v):
    return [v.x, v.y, v.z]


def render():
    spp = int(os.getenv("FLOCK_SPP", "64"))
    if spp < 1:
        raise ValueError("FLOCK_SPP must be positive")
    packages = Path(os.getenv("FLOCK_PACKAGES", Path.home() / "miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    if packages.is_dir():
        sys.path.append(str(packages))
    # Keep the DLL directory handle alive throughout capture.
    libs = os.add_dll_directory(str(packages / "numpy.libs")) if (packages / "numpy.libs").is_dir() else None
    import numpy as np

    m.ui = False
    setup = runpy.run_path(str(HERE / f"open_flock_{RENDERER}.py"))
    graph = setup["open_flock"](m)
    graph.markOutput("Average.output")
    avg = graph.get_pass("Average")
    avg.set_properties({"autoReset": False})
    status("compiling", spp=spp)
    for _ in range(8):
        renderFrame()
    cam = m.scene.camera
    linear = graph.get_output("Average.output")
    width, height = linear.width, linear.height
    if width * 2 != height * 3 or abs(cam.aspectRatio - 1.5) > 1e-5:
        raise RuntimeError(f"Unexpected camera framing {width}x{height}, aspect {cam.aspectRatio}")
    info = dict(
        renderer=RENDERER,
        width=width, height=height, spp=spp,
        camera=dict(position=xyz(cam.position), target=xyz(cam.target), up=xyz(cam.up),
                    focalLength=cam.focalLength, frameHeight=cam.frameHeight, aspectRatio=cam.aspectRatio,
                    apertureRadius=cam.apertureRadius, focus=cam.focalDistance),
        lights=[dict(name=light.name, active=light.active, intensity=xyz(light.intensity)) for light in m.scene.lights],
        environment=str(m.scene.envMap.path), environmentScale=m.scene.envMap.intensity,
        exposure=float(os.getenv("FLOCK_EXPOSURE", "0")), bounces=int(os.getenv("FLOCK_BOUNCES", "0")),
    )
    if RENDERER == "pt":
        pt = graph.get_pass("PT").properties
        info.update(glb=str(setup["GLB"]), pt={k: pt[k] for k in (
            "samplesPerPixel", "maxSurfaceBounces", "maxDiffuseBounces", "maxSpecularBounces",
            "maxTransmissionBounces", "useNEE", "useMIS")})
    else:
        ray = graph.get_pass("Ray").properties
        info.update(manifest=str(MANIFEST), ray={k: ray[k] for k in (
            "useSceneMeshes", "forcedLOD", "lodSwitchThreshold", "internalVisibilityMode", "stochasticTraversal")})
    print("Flock settings", info, flush=True)
    linear.to_numpy()  # Wait for shader startup and initial scene upload.
    avg.reset()
    start = time.perf_counter()
    for i in range(spp):
        if i % 32 == 0:
            status("rendering", completed=i, **info)
        renderFrame()
    rgb = linear.to_numpy().reshape(height, width, 4)[..., :3].copy()
    seconds = time.perf_counter() - start
    display = graph.get_output("Display.dst").to_numpy().reshape(height, width, 4)[..., :3].copy()
    if not np.isfinite(rgb).all() or np.ptp(rgb) <= 1e-6 or display.dtype != np.uint8:
        raise RuntimeError("Invalid or empty image. Check the Mogwai log for scene loading errors.")
    np.save(OUTPUT, rgb, allow_pickle=False)
    np.save(DISPLAY, display, allow_pickle=False)
    status("passed", completed=spp, seconds=seconds, linear=str(OUTPUT), display=str(DISPLAY), **info)
    print(f"Flock {spp} spp in {seconds:.2f}s -> {OUTPUT}", flush=True)


if "m" in globals():
    try:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        status("starting")
        render()
    except BaseException:
        error = traceback.format_exc()
        print(ascii(error), flush=True)
        status("failed", error=error)
    exit()
