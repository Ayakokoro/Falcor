"""Render the Checkerboards mesh reference in Falcor or load it in Mogwai."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCENE = HERE / "Checkerboards.pyscene"
BUILD = HERE.parents[1] / "build"
# Inferred from the paper's two filtered views, in pixels.
FILTER_SIGMA = .435
if "m" not in globals():
    release = BUILD / "windows-vs2022/bin/Release"
    if (release / "python/falcor").is_dir():
        os.environ["PATH"] = str(release) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(release / "python"))

import falcor as f
import numpy as np


def path_tracer(graph, low_res=False):
    graph.create_pass("Visibility", "GBufferRT" if low_res else "VBufferRT",
                      dict(samplePattern="Stratified", sampleCount=256))
    graph.create_pass("PT", "PathTracer", dict(samplesPerPixel=1, maxSurfaceBounces=8,
                                              useRussianRoulette=True))
    graph.add_edge("Visibility.vbuffer", "PT.vbuffer")
    graph.add_edge("Visibility.viewW", "PT.viewW")
    if low_res:
        for name in ("PT.color", "Visibility.posW", "Visibility.texC"):
            graph.mark_output(name)
    else:
        graph.create_pass("Accumulate", "AccumulatePass", dict(precisionMode="Single"))
        graph.add_edge("PT.color", "Accumulate.input")
        graph.mark_output("Accumulate.output")
    return graph


def save(output, rgb):
    from Generate import write_png
    if not np.isfinite(rgb).all() or rgb.std() == 0:
        raise RuntimeError("Unexpected path-traced radiance")
    np.save(output.with_suffix(".npy"), rgb)
    linear = np.clip(rgb, 0, 1)
    srgb = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4) - .055)
    pixels = np.rint(255*srgb).astype(np.uint8)
    write_png(output, pixels.shape[1], pixels.shape[0], pixels.tobytes())
    print(output, flush=True)
    return pixels


def filtered_reference(app, graph, n, samples, output, tent=False):
    """Accumulate radiance and first-hit probabilities with the same pixel filter."""
    cam = app.scene.camera
    w = n + 2
    app.resize_frame_buffer(w, w)
    # A one-pixel border keeps the filter footprint intact. Preserve focal length in pixels.
    cam.frameHeight = 24. * w / n
    cam.aspectRatio = 1.
    focal = n * cam.focalLength / 24.
    eye, target, up = (np.array([v.x, v.y, v.z]) for v in (cam.position, cam.target, cam.up))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    axes = np.stack((right, np.cross(forward, right)), axis=1)
    app.frame()  # Install the jitter pattern at the new resolution.
    sums = np.zeros((n, n, 6), dtype=np.float64)
    weight = 0.
    for _ in range(samples):
        app.frame()
        pos = graph.get_output("Visibility.posW").to_numpy().reshape(w, w, 4)
        u = graph.get_output("Visibility.texC").to_numpy().reshape(w, w, 2)[..., 0]
        rgb = graph.get_output("PT.color").to_numpy().reshape(w, w, 4)[..., :3]
        panel = pos[..., 1] > 1e-5  # Receiver and sky have y = 0.
        frame = np.dstack((rgb, panel & (u < .5), panel & (u >= .5), ~panel))

        # Falcor shares the subpixel jitter across a frame. Recover it from mesh hits.
        row, col = np.nonzero(panel)
        q = pos[row, col, :3] - eye
        offsets = (q @ axes) * (focal / (q @ forward))[:, None] + (w-1)*.5 - np.column_stack((col, row))
        delta = np.median(offsets, axis=0)
        if not np.all(np.abs(delta) <= .501) or np.max(np.abs(offsets - delta)) > .002:
            raise RuntimeError(f"Unexpected camera jitter {delta}")
        # GPISCameraRay uses a tent. Retain the Gaussian for the paper view.
        distances = np.arange(-1, 2) + delta[:, None]
        if tent:
            wx, wy = np.maximum(1.-np.abs(distances), 0.)
        else:
            wx, wy = np.exp(-.5 * (distances / FILTER_SIGMA)**2)
        horizontal = sum(a * frame[:, i:i+n] for i, a in enumerate(wx))
        sums += sum(a * horizontal[i:i+n] for i, a in enumerate(wy))
        weight += wx.sum() * wy.sum()
    result = (sums / weight).astype(np.float32)
    red, green, transmittance = result[..., 3:].transpose(2, 0, 1)
    if not np.allclose(red + green + transmittance, 1) or min(red.max(), green.max()) <= 0:
        raise RuntimeError("Invalid first-hit probabilities")
    if tent:
        folder = output / str(n)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder/"pt-first.npy", result[..., 3:])
        return save(folder/"pt.png", result[..., :3])
    stem = output / f"pt-{n}-{samples}spp-gaussian"
    np.savez(stem.with_suffix(".npz"), red=red, green=green, transmittance=transmittance)
    return save(stem.with_suffix(".png"), result[..., :3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--size", type=int, default=1024)
    sizes.add_argument("--low-res", action="store_true", help="Render 16 and 64 pixels with Gaussian filtering.")
    sizes.add_argument("--gpis-reference", action="store_true", help="Match the GPIS tent filter at 16 and 64 pixels.")
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=BUILD / "Checkerboards")
    args = parser.parse_args()
    low_res = args.low_res or args.gpis_reference
    n = 16 if low_res else args.size
    if min(n, args.samples) < 1:
        parser.error("Image size and sample count must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    app = f.Testbed(width=n, height=n, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = path_tracer(app.create_render_graph("CheckerboardsPT"), low_res)
    app.render_graph = graph
    app.load_scene(SCENE, build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    app.scene.camera.aspectRatio = 1.
    count = app.scene.stats["instancedTriangleCount"]
    if count != 150:
        raise RuntimeError(f"Expected 148 panel and 2 ground triangles, loaded {count}")
    if args.gpis_reference:
        for size in (16, 64):
            filtered_reference(app, graph, size, args.samples, args.output/"gpis", tent=True)
        return
    if args.low_res:
        from Generate import write_png
        preview = np.full((512, 1040, 3), 235, dtype=np.uint8)
        for size, x in ((16, 0), (64, 528)):
            pixels = filtered_reference(app, graph, size, args.samples, args.output)
            scale = 512 // size
            preview[:, x:x+512] = pixels.repeat(scale, 0).repeat(scale, 1)
        write_png(args.output / f"comparison-{args.samples}spp.png", 1040, 512, preview.tobytes())
        return
    app.frame()
    graph.get_pass("Accumulate").reset()
    for _ in range(args.samples):
        app.frame()
    rgb = graph.get_output("Accumulate.output").to_numpy().reshape(n, n, 4)[..., :3]
    save(args.output / f"pt-{n}-{args.samples}spp.png", rgb)


if "m" in globals():
    graph = path_tracer(f.RenderGraph("CheckerboardsPT"))
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE), buildFlags=f.SceneBuilderFlags.RTDontMergeStatic)
elif __name__ == "__main__":
    main()
