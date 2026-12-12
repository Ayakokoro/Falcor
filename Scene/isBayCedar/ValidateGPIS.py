"""Compare the two Bay Cedar cameras at 640 x 400. See README.md for inputs."""
import argparse
import json

import numpy as np

from RenderPT import HERE, OUTPUT, write_png
import falcor as f


WIDTH, HEIGHT, SAMPLES = 640, 400, 64
VIEWS = {"whole": "", "detail": "-detail"}


def capture_mesh_coverage():
    """Measure tree visibility using the PT scene, excluding its horizontal plane."""
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=WIDTH, height=HEIGHT, create_window=False, device=device)
    graph = app.create_render_graph("CedarCoverage")
    graph.create_pass("GB", "GBufferRT", {"samplePattern": "Stratified", "sampleCount": SAMPLES})
    graph.mark_output("GB.posW")
    app.render_graph = graph
    app.load_scene(HERE / "isBayCedar.pyscene", build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    app.scene.camera.aspectRatio = WIDTH / HEIGHT
    for suffix in VIEWS.values():
        if suffix:
            app.scene.camera.target = f.float3(-33, 30.6, 8)
            app.scene.camera.focalLength = 161
        coverage = np.zeros((HEIGHT, WIDTH), np.float32)
        for _ in range(SAMPLES):
            app.frame()
            pos = graph.get_output("GB.posW").to_numpy().reshape(HEIGHT, WIDTH, 4)
            # Sky returns zero. Both the plane and the foot of the tree are at y = 0.
            coverage += (pos[..., 1] > 1.e-4) / SAMPLES
        if not 0 < coverage.mean() < 1:
            raise RuntimeError("Invalid triangle reference mask")
        np.save(OUTPUT / f"cedar-mesh{suffix}.coverage.npy", coverage)
        mask = np.rint(coverage * 255).astype(np.uint8)
        write_png(OUTPUT / f"cedar-mesh{suffix}.coverage.png", np.repeat(mask[..., None], 3, axis=2))


def compare(suffix):
    def load(name, coverage=False):
        ending = ".coverage.npy" if coverage else ".npy"
        data = np.load(OUTPUT / f"cedar-{name}{suffix}{ending}")
        scale = 3 if name == "pt-1920" else 1
        shape = (HEIGHT * scale, WIDTH * scale) + (() if coverage else (3,))
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f"Invalid input {name}{suffix}{ending}")
        return data

    ref = load("mesh", True)
    rgb = load("pt-1920").reshape(HEIGHT, 3, WIDTH, 3, 3).mean(axis=(1, 3))
    results = {"mesh": {"coverage": float(ref.mean())}}
    for name in ("gpis-mean-only", "gpis", "gpis-513"):
        mask = load(name + "-primary", True)
        diff = load(name) - rgb
        results[name] = {
            "coverage": float(mask.mean()),
            "coverage_mae": float(np.abs(mask - ref).mean()),
            "linear_rgb_mae": float(np.abs(diff).mean()),
            "linear_rgb_rmse": float(np.sqrt(np.mean(diff ** 2))),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-mesh", action="store_true", help="Reuse previous mesh coverage arrays.")
    args = parser.parse_args()
    if not args.reuse_mesh:
        capture_mesh_coverage()
    report = {view: compare(suffix) for view, suffix in VIEWS.items()}
    data = json.dumps(report, indent=2)
    print(data)
    (OUTPUT / "gpis-metrics.json").write_text(data + "\n", encoding="utf8")
