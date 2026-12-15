"""Compare the two new fits on repeated, paired Falcor camera samples."""
import argparse
import numpy as np

from RenderGPIS import OUT, SCENE, configure_camera, f, make_renderer


def capture(app, n, variant, macro, batches, spp):
    key = ("macro-" if macro else "") + variant
    print(n, key, batches, "x", spp, flush=True)
    graph = make_renderer(app.create_render_graph(f"repeat-{n}-{key}"),
                          OUT/str(n)/(variant+".vdb"), 16 if macro else None, seed=6185721)
    graph.create_pass("Hit", "AccumulatePass", dict(precisionMode="Single"))
    graph.add_edge("GPIS.firstHit" if macro else "GPIS.hitInfo", "Hit.input")
    graph.mark_output("Hit.output")
    graph.mark_output("Accumulate.output")
    app.render_graph = graph
    app.frame()
    results = []
    for _ in range(batches):
        # Reset only the two sums, leaving the GPIS frame/seed index running.
        for name in ("Hit", "Accumulate"):
            graph.get_pass(name).reset()
        for _ in range(spp):
            app.frame()
        hit = graph.get_output("Hit.output").to_numpy().reshape(n, n, 4)
        rgb = graph.get_output("Accumulate.output").to_numpy().reshape(n, n, 4)
        results.append(np.dstack((rgb[..., :3], 1.-hit[..., 3 if macro else 0])))
    result = np.stack(results)
    if not np.isfinite(result).all() or not np.all((result[..., 3] >= 0) & (result[..., 3] <= 1)):
        raise ValueError(key)
    if not np.any(result.std(0) > 1e-5):
        raise RuntimeError("Identical batches")
    return key, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--spp", type=int, default=1024)
    args = parser.parse_args()
    if args.batches < 2 or args.spp < 1:
        parser.error("Use at least two positive-sized batches.")
    app = f.Testbed(width=16, height=16, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE, build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    configure_camera(app.scene.camera)
    for size in (16, 64):
        app.resize_frame_buffer(size, size)
        data = dict(capture(app, size, stage, use_macro, args.batches, args.spp)
                    for stage in ("joint", "signed") for use_macro in (False, True))
        np.savez(OUT/str(size)/"joint-camera.npz", **data, spp=args.spp)
