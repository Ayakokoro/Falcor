"""Mogwai entry point for render_refined.py. Record the linear M1 image and first hits."""
import json
import os
from pathlib import Path
import runpy
import sys
import time
import traceback

out = Path(os.environ["MOANA_REFINED_OUT"])
progress = out / "results.txt"
width, height, spp = 1280, 540, 1024


def capture():
    packages = Path(os.getenv("MOANA_PACKAGES", "C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages"))
    sys.path.append(str(packages))
    dlls = os.add_dll_directory(str(packages / "numpy.libs"))
    import numpy as np

    start = time.perf_counter()
    m.ui = False
    # Exercise the same entry point as File > Load Script, including the preview branch.
    manifest = Path(os.environ["MOANA_REFINED_MANIFEST"])
    entry = {"scene-refined.json": "open_refined.py", "scene-subset.json": "open_subset.py",
             "scene-leaf.json": "open_leaf.py", "scene-detail.json": "open_detail.py"}[manifest.name]
    runpy.run_path(str(manifest.with_name(entry)), init_globals={"m": m})
    graph = m.activeGraph
    if entry == "open_refined.py":
        assert graph.name == "Moana refined forest 1280x540"
    else:
        import hashlib
        assert graph.name == "Moana M1 subset " + hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    graph.markOutput("Average.output")
    graph.markOutput("Ray.color")
    ray = graph.get_pass("Ray")
    avg = graph.get_pass("Average")

    def pixels(name):
        frame = graph.get_output(name)
        assert (frame.width, frame.height) == (width, height)
        image = frame.to_numpy().reshape(height, width, 4).copy()
        assert np.isfinite(image).all()
        return image

    for _ in range(5):
        renderFrame()
    loaded = time.perf_counter() - start
    m.scene.camera = m.scene.cameras[0]
    ray.set_properties({"outputVoxelFootprint": True})
    for _ in range(3):
        renderFrame()
    cam = m.scene.camera
    assert cam.name == "M1 - Forest coast 1 to 1" and abs(cam.focalLength - 2100) < 1e-3
    assert abs(cam.aspectRatio - width / height) < 1e-5 and abs(cam.frameHeight - 24) < 1e-5
    diag = pixels("Ray.color")
    assert (diag[:, :, 3] > 0).any()
    np.save(out / "coast-diag.npy", diag)
    ray.set_properties({"outputVoxelFootprint": False})
    for _ in range(2):
        renderFrame()
    avg.reset()
    start = time.perf_counter()
    for i in range(spp):
        if i % 128 == 0:
            progress.write_text(f"rendering {i}/{spp}")
        renderFrame()
    image = pixels("Average.output")[:, :, :3]
    assert np.ptp(image) > 0.01
    np.save(out / "coast.npy", image)
    data = dict(view=cam.name, resolution=[width, height], focal_mm=cam.focalLength,
                frame_height_mm=cam.frameHeight, spp=spp, load_seconds=loaded,
                render_seconds=time.perf_counter() - start, mean=float(image.mean()))
    (out / "metrics.json").write_text(json.dumps(data, indent=2))


try:
    progress.write_text("loading")
    capture()
    progress.write_text("complete")
except BaseException:
    progress.write_text(traceback.format_exc(), encoding="utf-8")
exit()
