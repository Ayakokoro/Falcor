"""Arcade, one directional light, 1024 spp. Run with the transfer study plugin.

    python -B scripts/moana_comparison/joint_visibility/arcade_render.py 256 512

Use --check to validate the inputs without starting Mogwai.
"""
import json
import os
from pathlib import Path
import sys
import time
import traceback

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[3]
RUNTIME = REPO / "build/moana-transfer/runtime"
CASES = {256: "arcade-256", 512: "arcade-di"}
# (internalVisibilityMode, jointMode). All four use jointLight = 1.
MODES = {"off": (2, 0), "mask": (1, 0), "exp": (2, 2), "raw": (2, 1)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def setup(n):
    orig = REPO / "build/voxel-area-comparison" / CASES[n]
    job = REPO / "captures/arcade-joint" / str(n)
    cfg = read(orig / "cfg.json")
    assert cfg["spp"] == 1024 and cfg["warmup"] == 64
    assert cfg["n"] == cfg["params"]["outputResolution"] == n
    assert cfg["params"]["maxBounce"] == 0 and cfg["params"]["lambertDiffuse"]
    control = read(REPO / "captures/Falcor-area-visibility" / CASES[n] / "project/control.json")
    ref = control["passes"]["ref"]
    assert ref["camera"] == cfg["camera"] and ref["direction"] == cfg["angles"]["project"]
    assert control["metrics"]["spp"] == cfg["spp"] and control["metrics"]["mode"] == "DI"
    return orig, job, cfg


def preflight(n):
    import numpy as np
    orig, job, cfg = setup(n)
    for path in (RUNTIME / "Mogwai.exe", RUNTIME / "plugins/Voxelization.dll", orig / "light.pyscene"):
        if not path.is_file():
            raise FileNotFoundError(path)
    for mode in ("off", "mask"):
        old = np.load(orig / f"project-{mode}.npy", allow_pickle=False)
        assert old.shape == (n, n, 3) and np.isfinite(old).all()
    base = job / "bake/cluster.bin"
    mat = base.with_suffix(".bin.vmat")
    mask = base.with_suffix(".bin.vbm")
    header = np.fromfile(mat, "<u4", count=8)
    assert header[:4].tolist() == [0x32544d56, 2, 80, 12] and base.stat().st_size > 0
    nodes = int(header[4])
    lobes, rest = divmod(mat.stat().st_size - 80 - 12 * nodes, 44)
    assert lobes > 0 and rest == 0
    assert np.fromfile(mask, "<u4", count=7).tolist() == [0x314d4256, 1, 48, 68, 4, 32, nodes]
    assert mask.stat().st_size == 48 + 68 * nodes
    fit = job / "fit"
    data = fit / "gpu.bin"
    gpu = np.fromfile(data, "<f4", count=32)
    # The transfer shader skips two coefficient arrays before the raw rows.
    # Each row stores 64 projected masses and 64 joint masses for light 1.
    assert gpu[12:14].tolist() == [lobes, 128], (gpu[12:14], lobes)
    assert data.stat().st_size == 4 * (32 + lobes * (2 + 128))
    light = -np.array(cfg["angles"]["project"])
    probes = np.fromfile(job / "bake/lights.f32", "<f4").reshape(4, 3)
    np.testing.assert_allclose(probes[1], light, atol=1e-6, rtol=0)
    if gpu[3:6].any():
        np.testing.assert_allclose(gpu[3:6], light, atol=1e-6, rtol=0)
    assert (fit / "lut.f16").stat().st_size == 32**3 * 4 * 2
    print(f"Arcade {n}, {nodes} records, {lobes} lobes, 128 floats per raw row", flush=True)


def capture(n):
    # Executed inside the transfer-test Mogwai process.
    orig, job, cfg = setup(n)
    dest = job / "render"
    packages = Path("C:/Users/user/miniconda3/envs/gaussian_splatting/Lib/site-packages")
    sys.path.append(str(packages))
    dlls = os.add_dll_directory(str(packages / "numpy.libs"))
    import numpy as np
    m.ui = False
    m.loadScene(str(orig / "light.pyscene"))
    camera = m.scene.camera
    camera.aspectRatio = 1.
    settings = m.scene.renderSettings
    settings.useEnvLight = False
    settings.useEmissiveLights = False
    settings.useAnalyticLights = True
    m.scene.renderSettings = settings
    assert not m.scene.envMap and len(m.scene.lights) == 1
    sun = list(m.scene.lights)[0]
    sun.direction = float3(*cfg["angles"]["project"])
    graph = RenderGraph("Arcade visibility")
    props = dict(cfg["params"], voxelFile=str(job / "bake/cluster.bin"), internalVisibilityMode=2)
    ray = createPass("RayMarchingPass", props)
    acc = createPass("AccumulatePass", dict(enabled=True, autoReset=False, precisionMode="Double",
                                             outputFormat="RGBA32Float"))
    graph.addPass(ray, "Ray")
    graph.addPass(acc, "Average")
    graph.addEdge("Ray.color", "Average.input")
    graph.markOutput("Average.output")
    m.addGraph(graph)
    m.setActiveGraph(graph)

    def grab():
        return graph.get_output("Average.output").to_numpy().reshape(n, n, 4)[..., :3].copy()

    def xyz(v):
        return [v.x, v.y, v.z]

    for _ in range(12):
        renderFrame()
    np.testing.assert_allclose(xyz(sun.intensity), [np.pi] * 3, atol=1e-6, rtol=0)
    np.testing.assert_allclose(xyz(sun.direction), cfg["angles"]["project"], atol=1e-6, rtol=0)
    for key, expected in cfg["camera"].items():
        actual = getattr(camera, key)
        if isinstance(expected, list):
            actual = xyz(actual)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)

    spp, warm = cfg["spp"], cfg["warmup"]
    for mode, (internal, model) in MODES.items():
        ray.set_properties(dict(internalVisibilityMode=internal, jointMode=model, jointLight=1, jointSeed=0))
        for _ in range(warm):
            renderFrame()
        assert ray.properties["jointMode"] == model and ray.properties["jointLight"] == 1
        assert ray.properties["internalVisibilityMode"] == internal and ray.properties["lambertDiffuse"]
        grab()
        acc.reset()
        start = time.perf_counter()
        for _ in range(spp):
            renderFrame()
        rgb = grab()
        elapsed = time.perf_counter() - start
        assert np.isfinite(rgb).all() and rgb.max() > 0
        p = dest / f"project-{mode}"
        np.save(p.with_suffix(".npy"), rgb)
        meta = dict(scene="Arcade", resolution=n, samples=spp, warmup=warm, seed=warm,
                    jointSeed=0, jointMode=model, jointLight=1, internalVisibilityMode=internal,
                    light="project", mode=mode, seconds=elapsed, lambertDiffuse=True,
                    camera=cfg["camera"], direction=xyz(sun.direction), intensity=xyz(sun.intensity))
        if mode in ("off", "mask"):
            diff = rgb.astype(float) - np.load(orig / p.with_suffix(".npy").name, allow_pickle=False)
            meta.update(old_rmse=float(np.sqrt(np.mean(diff**2))), old_max_abs=float(abs(diff).max()))
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print("Measured", n, mode, elapsed, float(rgb.mean()), meta.get("old_rmse"), flush=True)


def verify(n):
    import numpy as np
    orig, job, cfg = setup(n)
    out = job / "render"
    images = {}
    for mode, (internal, model) in MODES.items():
        meta = read(out / f"project-{mode}.json")
        assert meta["mode"] == mode and meta["resolution"] == n and meta["seconds"] > 0
        assert meta["jointLight"] == 1 and meta["jointMode"] == model and meta["internalVisibilityMode"] == internal
        assert meta["samples"] == cfg["spp"] and meta["seed"] == cfg["warmup"] and meta["jointSeed"] == 0
        a = images[mode] = np.load(out / f"project-{mode}.npy", allow_pickle=False)
        assert a.shape == (n, n, 3) and np.isfinite(a).all() and a.max() > 0
        if mode in ("off", "mask"):
            # Prior Arcade captures used a different projection backend.
            diff = a.astype(float) - np.load(orig / f"project-{mode}.npy", allow_pickle=False)
            rmse = float(np.sqrt(np.mean(diff**2)))
            np.testing.assert_allclose([rmse, abs(diff).max()], [meta["old_rmse"], meta["old_max_abs"]])
            print(n, mode, "vs archived RGB RMSE", rmse, "max", abs(diff).max())
        if mode != "off":
            delta = images["off"] - a
            assert delta.min() >= -2e-6 and delta.max() > 1e-6, (n, mode, delta.min(), delta.max())
    print(n, "raw vs exp RGB RMSE", np.sqrt(np.mean((images["raw"] - images["exp"])**2)), flush=True)


def render(n):
    import ctypes
    import subprocess
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    _, job, _ = setup(n)
    dest = job / "render"
    dest.mkdir(exist_ok=True)
    status = dest / "status.txt"
    status.write_text("running")
    env = dict(os.environ, JOINT_FIT=str(job / "fit"), ARCADE_CAPTURE_SIZE=str(n), FALCOR_DEVMODE="0")
    args = [str(RUNTIME / "Mogwai.exe"), "--headless", "--width", str(n), "--height", str(n),
            "--script", str(SCRIPT), "--logfile", str(dest / "mogwai.log")]
    with (dest / "stdout.log").open("wb") as log:
        result = subprocess.run(args, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode or status.read_text(encoding="utf8") != "ok":
        raise RuntimeError(n, result.returncode, status.read_text(encoding="utf8"), dest / "stdout.log")
    verify(n)


if "ARCADE_CAPTURE_SIZE" in os.environ:
    from falcor import *
    size = int(os.environ["ARCADE_CAPTURE_SIZE"])
    status = REPO / "captures/arcade-joint" / str(size) / "render/status.txt"
    try:
        capture(size)
        status.write_text("ok")
    except BaseException:
        status.write_text(traceback.format_exc(), encoding="utf8")
        print(traceback.format_exc(), flush=True)
    exit()
elif __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="+", type=int, choices=CASES)
    parser.add_argument("--check", action="store_true", help="Only check the input files")
    parser.add_argument("--verify", action="store_true", help="Only check the rendered images")
    args = parser.parse_args()
    for size in args.sizes:
        if args.verify:
            verify(size)
        else:
            preflight(size)
            if not args.check:
                render(size)
