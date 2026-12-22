"""Render the exported closed triangulation with Falcor's PathTracer."""

import argparse
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCENE = HERE / "SpinodoidMesh.pyscene"
if "m" not in globals():
    release = ROOT / "build/windows-vs2022/bin/Release"
    if (release / "python/falcor").is_dir():
        os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(release / "python"))
import falcor as f  # noqa: E402 - load the release Python bindings


def graph(g, check_projection=False):
    g.create_pass(
        "Visibility",
        "GBufferRT" if check_projection else "VBufferRT",
        dict(samplePattern="Stratified", sampleCount=256),
    )
    if check_projection:
        g.mark_output("Visibility.posW")
    g.create_pass(
        "PathTracer", "PathTracer", dict(samplesPerPixel=1, maxSurfaceBounces=8, useRussianRoulette=True)
    )
    g.create_pass("Accumulate", "AccumulatePass", dict(precisionMode="Single"))
    g.add_edge("Visibility.vbuffer", "PathTracer.vbuffer")
    g.add_edge("Visibility.viewW", "PathTracer.viewW")
    g.add_edge("PathTracer.color", "Accumulate.input")
    g.mark_output("Accumulate.output")
    return g


def verify(g, w, angle, span, distance):
    """Project the actual GBuffer hits through the GPIS pinhole camera."""
    import numpy as np

    pos = g.get_output("Visibility.posW").to_numpy().reshape(w, w, 4)
    y, x = np.nonzero(pos[..., 3] != 0)
    a = np.deg2rad(angle)
    s, c = np.sin(a), np.cos(a)
    d = pos[y, x, :3].astype(float) - distance * np.array([-s, 0.0, c])
    q = d @ np.array([[c, 0.0, s], [0.0, -1.0, 0.0]]).T
    q *= w * distance / (span * (d @ np.array([s, 0.0, -c])))[:, None]
    offset = q + (w - 1) * 0.5 - np.column_stack((x, y))
    if len(x) < w * w // 10 or np.abs(offset).max() > 0.51 or np.ptp(offset, axis=0).max() > 0.01:
        raise RuntimeError("The mesh renderer and the GPIS pinhole projections differ")
    print(
        "Projection verified, bounds",
        x.min(),
        x.max(),
        y.min(),
        y.max(),
        "spread in pixels",
        np.ptp(offset, axis=0),
    )
    return np.ptp(offset, axis=0)


def main():
    import base64
    import time
    import numpy as np
    from RenderGPIS import view, RANGE, SPAN

    sys.path.insert(0, str(HERE.parent / "Poplar"))
    try:
        from Report import png
    finally:
        sys.path.pop(0)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--spp", type=int, default=512)
    p.add_argument("--name", default="specimen")
    p.add_argument("--studio", action="store_true", help="Add the receiving plane for the presentation image")
    p.add_argument(
        "--angle", type=int, help="Match the GPIS transmission camera for a reflected-light control"
    )
    args = p.parse_args()
    out = ROOT / "build/Spinodoid"
    out.mkdir(exist_ok=True, parents=True)
    w = args.size
    app = f.Testbed(width=w, height=w, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    g = graph(app.create_render_graph("Spinodoid PT"), args.angle is not None)
    app.render_graph = g
    app.load_scene(HERE / "SpinodoidStudio.pyscene" if args.studio else SCENE)
    if args.angle is not None:
        view(app.scene.camera, args.angle)
    app.frame()
    spread = verify(g, w, args.angle, SPAN, RANGE) if args.angle is not None else np.zeros(2)
    g.get_pass("Accumulate").reset()
    t = time.perf_counter()
    for s in range(args.spp):
        app.frame()
        if (s + 1) % 128 == 0:
            print(s + 1, "samples", time.perf_counter() - t)
    image = g.get_output("Accumulate.output").to_numpy().reshape(w, w, 4)[..., :3]
    assert np.isfinite(image).all() and image.max() > 0 and image.std() > 0.025
    np.savez_compressed(
        out / (args.name + ".npz"),
        image=image,
        spp=args.spp,
        projection_spread=spread,
        angle=-1 if args.angle is None else args.angle,
    )
    srgb = np.where(image <= 0.0031308, 12.92 * image, 1.055 * np.maximum(image, 0.0) ** (1.0 / 2.4) - 0.055)
    (out / (args.name + ".png")).write_bytes(base64.b64decode(png(srgb).split(",")[1]))
    print("mean", image.mean(), image.max(), "elapsed", time.perf_counter() - t)


if "m" in globals():
    m = globals()["m"]
    spin_pt = graph(f.RenderGraph("Spinodoid PT"))
    m.addGraph(spin_pt)
    m.setActiveGraph(spin_pt)
    m.loadScene(str(SCENE))
elif __name__ == "__main__":
    main()
