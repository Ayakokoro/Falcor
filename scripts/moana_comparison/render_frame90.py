"""Render the assembled Frame 90 replacements once. Run with Python and OpenEXR."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(os.getenv("MOANA_GRIDS", "C:/Users/user/MoanaVoxelBakes")).resolve()
SCENE = ROOT / "refined/frame90"
MANIFEST = SCENE / "scene-frame90.json"
CAMERA = ROOT / "comparison/frame90-1024spp/camera.json"
OUT = SCENE / "render"
STATUS = OUT / "status.txt"
WIDTH, HEIGHT, SPP = 1280, 540, 1024


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def capture():
    from falcor import RenderGraph, createPass, float3

    pkg = Path(os.getenv("MOANA_PACKAGES", "C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    sys.path.append(str(pkg))
    dlls = os.add_dll_directory(str(pkg / "numpy.libs"))
    import numpy as np

    m.ui = False
    m.resizeFrameBuffer(WIDTH, HEIGHT)
    m.loadScene(str(ROOT / "hybrid/forest.pyscene"))
    settings = m.scene.renderSettings
    settings.useAnalyticLights = settings.useEmissiveLights = False
    settings.useEnvLight = True
    m.scene.renderSettings = settings
    graph = RenderGraph("Moana Frame 90 refined")
    graph.addPass(createPass("RayMarchingPass", dict(
        voxelScene=str(MANIFEST), outputResolution=WIDTH, drawMode=0, maxBounce=0,
        showEnvironmentBackground=True, lambertDiffuse=True)), "Ray")
    # The camera moves on the lens disk for every sample. Never reset on that motion.
    graph.addPass(createPass("AccumulatePass", dict(
        precisionMode="Double", autoReset=False, enabled=True, outputFormat="RGBA32Float",
        outputSize="Fixed", fixedOutputSize=[WIDTH, HEIGHT])), "Average")
    graph.addEdge("Ray.color", "Average.input")
    graph.markOutput("Average.output")
    graph.markOutput("Ray.color")
    m.addGraph(graph)
    m.setActiveGraph(graph)

    view = read(CAMERA)
    eye, target, up = (np.array(view[k]) for k in ("eye", "target", "up"))
    forward = (target-eye) / np.linalg.norm(target-eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    vertical = np.cross(right, forward)
    m.scene.camera = m.scene.cameras[1]
    cam = m.scene.camera
    cam.position = float3(*eye.tolist())
    cam.target = float3(*(eye + forward * view["focus"]).tolist())
    cam.up = float3(*up.tolist())
    cam.nearPlane, cam.farPlane = 2.0, 100000.0
    cam.focalDistance, cam.apertureRadius = view["focus"], 0.0
    cam.frameHeight, cam.aspectRatio = view["frameHeight"], WIDTH/HEIGHT
    focal = 0.5 * view["frameHeight"] * WIDTH/HEIGHT / math.tan(math.radians(view["fov"]) * 0.5)
    cam.focalLength = focal
    for _ in range(5):
        renderFrame()
    cam.aspectRatio, cam.focalLength = WIDTH/HEIGHT, focal

    def pixels(name):
        image = graph.get_output(name).to_numpy().reshape(HEIGHT, WIDTH, 4).copy()
        fov = math.degrees(2 * math.atan(cam.frameHeight * cam.aspectRatio / (2 * cam.focalLength)))
        if abs(fov - view["fov"]) > 1e-4 or not np.isfinite(image).all():
            raise ValueError("Invalid Frame 90 camera or framebuffer")
        return image

    ray = graph.get_pass("Ray")
    if not ray.properties["lambertDiffuse"]:
        raise RuntimeError("Lambert shading is disabled")
    ray.set_properties({"outputVoxelFootprint": True})
    for _ in range(3):
        renderFrame()
    diagnostic = pixels("Ray.color")
    hits = {}
    for index, proto in enumerate(read(MANIFEST)["prototypes"], start=1):
        name = Path(proto["file"]).stem
        if name in ("mountainB-right", "mountainB-center"):
            mask = (diagnostic[:, :, 2] == index) & (diagnostic[:, :, 3] == 1)
            if not mask.any() or not (diagnostic[mask, 1] > 0).all():
                raise ValueError(f"No visible voxels in {name}")
            hits[name] = dict(pixels=int(mask.sum()), median_edge_px=float(np.median(1 / diagnostic[mask, 1])))
    if len(hits) != 2:
        raise ValueError("Both replacement grids are required")
    print("Fine grid hits", hits, flush=True)
    ray.set_properties({"outputVoxelFootprint": False})
    for _ in range(2):
        renderFrame()
    graph.get_pass("Average").reset()
    for i in range(SPP):
        if i % 64 == 0:
            STATUS.write_text(f"rendering {i}/{SPP}")
        radius = view["lensRadius"] * math.sqrt((((i*683) % SPP) + 0.5) / SPP)
        theta = i * 2.399963229728653
        cam.position = float3(*(eye + radius * (math.cos(theta)*right + math.sin(theta)*vertical)).tolist())
        renderFrame()
    frame = pixels("Average.output")[:, :, :3]
    if np.ptp(frame) < 0.02:
        raise ValueError("Empty frame")
    np.save(OUT / "frame.npy", frame)
    record = dict(resolution=[WIDTH, HEIGHT], spp=SPP, lambertDiffuse=True, focal_mm=cam.focalLength,
                  camera=str(CAMERA), scene=str(MANIFEST), first_hits=hits, preview_EV=1.5,
                  manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    (OUT / "capture.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def export(folder):
    import numpy as np
    import OpenEXR
    from PIL import Image

    frame = np.load(folder / "frame.npy")
    if frame.shape != (HEIGHT, WIDTH, 3) or not np.isfinite(frame).all():
        raise ValueError("Invalid captured frame")
    path = folder / "frame.tmp.exr"
    header = dict(compression=OpenEXR.ZIP_COMPRESSION, software="Falcor Mogwai",
                  comments="Frame 90 / local refinement / Lambert / 1024 spp / linear RGB")
    channels = {k: np.ascontiguousarray(frame[:, :, i], dtype=np.float32) for i, k in enumerate("RGB")}
    OpenEXR.File(header, channels).write(str(path))
    loaded = OpenEXR.File(str(path), separate_channels=True).channels()
    # OpenEXR replaces the input dictionary's arrays with Channel objects.
    if not all(np.array_equal(loaded[k].pixels, frame[:, :, i]) for i, k in enumerate("RGB")):
        raise ValueError("EXR round-trip mismatch")
    path.rename(folder / "frame.exr")
    x = np.clip(frame * 2**1.5, 0, 1)
    srgb = np.where(x <= 0.0031308, 12.92*x, 1.055*x**(1/2.4) - 0.055)
    Image.fromarray(np.rint(255*srgb).astype(np.uint8)).save(folder / "preview.png")


def render():
    repo = Path(__file__).resolve().parents[2]
    exe = repo / "build/windows-ninja-msvc/bin/Release/Mogwai.exe"
    manifest = read(MANIFEST)
    files = [Path(p["file"]).resolve(strict=True) for p in manifest["prototypes"]]
    required = [SCENE / "coarse/isMountainB.bin", SCENE / "right/mountainB-right.bin",
                SCENE / "center/mountainB-center.bin"]
    if not all(p in files for p in required) or len(files) != 12:
        raise ValueError("Unexpected Frame 90 grid list")
    if (OUT / "frame.exr").exists():
        raise FileExistsError(OUT / "frame.exr")
    STATUS.write_text("loading")
    with (OUT / "stdout.log").open("wb") as log:
        proc = subprocess.run([exe, "--headless", "--script", Path(__file__).resolve(),
                               "--logfile", OUT / "mogwai.log"], cwd=repo,
                              env=dict(os.environ, FALCOR_DEVMODE="0", MOANA_GRIDS=str(ROOT)),
                              stdout=log, stderr=subprocess.STDOUT, timeout=900)
    if proc.returncode or STATUS.read_text(encoding="utf-8") != "captured":
        raise RuntimeError(f"Mogwai exit {proc.returncode}: {STATUS.read_text(encoding='utf-8')}")
    output = (OUT / "stdout.log").read_bytes()
    expected = [b"Loaded 12 voxel prototypes and 12 instances.", b"Ocean mesh: 15592264", b"Coast mesh: 57700"]
    if not all(tag in output for tag in expected + [p.name.encode() for p in files]):
        raise ValueError("Unexpected geometry in Mogwai log")
    STATUS.write_text("exporting")
    export(OUT)
    STATUS.write_text("complete")
    print(OUT / "frame.exr", flush=True)


if "m" in globals():
    try:
        capture()
        STATUS.write_text("captured")
    except BaseException:
        STATUS.write_text(traceback.format_exc(), encoding="utf-8")
    exit()
elif __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        render()
    except Exception:
        STATUS.write_text(traceback.format_exc(), encoding="utf-8")
        raise
