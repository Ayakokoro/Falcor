"""Compare first-hit reflectance of the grooved mesh and its GPIS LOD at native 32 x 20."""
import argparse
import json
import math

import falcor as f
import numpy as np

from Generate import GROOVES, SWATCHES, write_png
from RenderGPIS import ASSETS, HERE, OUT, SCENE, bake, setup


W, H = 32, 20
VIEWS = {"top": 0., "left": -.5, "right": .5}
ROI = np.s_[5:15, 7:25]  # fixed interior, away from the sides in all three views
CASES = {
    "fine": ("surface", "fine", "mean"),
    "mean": ("surface", "filtered", "mean"),
    "acf": ("acf", "filtered", "coupled"),
    "gradient": ("gradient", "filtered", "coupled"),
    "coupled": ("surface", "filtered", "coupled"),
}


def display(name, image):
    rgb = np.clip(image[..., :3], 0., 1.)
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    pixels = np.rint(255 * srgb).astype(np.uint8)
    write_png(OUT / (name + ".png"), pixels)
    if name == "top-coupled":
        write_png(OUT / "top-coupled-16x.png", pixels.repeat(16, axis=0).repeat(16, axis=1))


def view(app, slope):
    camera = app.scene.camera
    camera.position = f.float3(slope, 1, 0) * (100. / math.hypot(slope, 1))
    camera.target = f.float3(0)
    camera.up = f.float3(0, 0, -1)
    camera.focalLength = 1500.
    camera.frameHeight = 24.
    camera.aspectRatio = W / H


def preview(app):
    # Lit close-up only. All subsequent comparisons operate on unlit albedo.
    graph = app.create_render_graph("Groove profile")
    graph.create_pass("V", "VBufferRT", {"samplePattern": "Stratified", "sampleCount": 64})
    graph.create_pass("PT", "PathTracer", {"samplesPerPixel": 1, "maxSurfaceBounces": 6})
    graph.create_pass("A", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("V.vbuffer", "PT.vbuffer")
    graph.add_edge("V.viewW", "PT.viewW")
    graph.add_edge("PT.color", "A.input")
    graph.mark_output("A.output")
    app.render_graph = graph
    camera = app.scene.camera
    camera.up = f.float3(0, 1, 0)
    camera.aspectRatio = W / H
    for name, pos, target, lens in [
        ("plate-pt", (.68, 2.4, 3.6), (0, -.09, 0), 63.),
        ("profile-pt", (0, .65, 1.15), (0, -.005, .535), 95.),
    ]:
        camera.position = f.float3(*pos)
        camera.target = f.float3(*target)
        camera.focalLength = lens
        for _ in range(64):
            app.frame()
        image = graph.get_output("A.output").to_numpy()
        if not np.isfinite(image).all() or image[..., :3].max() <= 0:
            raise ValueError("Invalid PT preview")
        display(name, image)


def mesh_reference(app, samples):
    # The three patches are constant. Use the actual first-hit UV to avoid BSDF terms.
    srgb = np.array(SWATCHES) / 255.
    colors = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    graph = app.create_render_graph("Triangle reference")
    graph.create_pass("Mesh", "GBufferRT", {"samplePattern": "Stratified", "sampleCount": 256})
    graph.mark_output("Mesh.texC")
    graph.mark_output("Mesh.posW")
    app.render_graph = graph

    def trace():
        app.frame()
        pos = graph.get_output("Mesh.posW").to_numpy()
        u = graph.get_output("Mesh.texC").to_numpy()[..., 0]
        mask = pos[..., 3] > 0.
        rgba = np.zeros_like(pos)
        rgba[mask, :3] = colors[(u[mask] * 3).astype(int)]
        rgba[..., 3] = mask
        return pos, rgba

    view(app, 0.)
    _, high = trace()
    display("top-resolved", high)
    row = high[high.shape[0] // 2]
    stripe = row[row[:, 3] > 0, 2] > .5
    if not stripe[0] or stripe[-1] or np.count_nonzero(np.diff(stripe)) != 2 * GROOVES - 1:
        raise ValueError(f"Expected {GROOVES} blue-left, red-right grooves")

    app.resize_frame_buffer(W, H)
    result = {}
    for key, slope in VIEWS.items():
        print("Tracing mesh", key, flush=True)
        view(app, slope)
        s, c = slope / math.hypot(1., slope), 1. / math.hypot(1., slope)
        image = np.zeros((H, W, 4), dtype=np.float64)
        for _ in range(samples):
            pos, rgba = trace()
            # Project hit points back to the sensor and splat each uniform sample
            # onto adjoining pixel centers. This integrates the same unit tent as GPIS.
            hit = rgba[..., 3] > 0
            x, y, z = pos[hit, :3].T.astype(np.float64)
            scale = (H * 1500. / 24.) / (100. - s*x - c*y)
            u = (c*x - s*y)*scale + .5*(W - 1)
            v = z*scale + .5*(H - 1)
            i, j = np.floor(u).astype(int), np.floor(v).astype(int)
            if i.min() < 0 or i.max() >= W-1 or j.min() < 0 or j.max() >= H-1:
                raise ValueError("The board must fit inside the sensor with one pixel of margin")
            for a in (i, i + 1):
                for b in (j, j + 1):
                    w = (1. - np.abs(u-a)) * (1. - np.abs(v-b))
                    np.add.at(image, (b, a), w[:, None] * rgba[hit])
        result[key] = image / samples
    return result


def record(name, image, ref):
    if not np.isfinite(image).all():
        raise ValueError(f"Nonfinite image {name}")
    display(name, image)
    np.save(OUT / f"{name}.npy", image)
    rgb, alpha = image[ROI][..., :3], image[ROI][..., 3]
    if alpha.mean() < .98:
        raise ValueError(f"Unexpected holes in {name}")
    return {"mean_rgb": (rgb.sum((0, 1)) / alpha.sum()).tolist(), "coverage": float(alpha.mean()),
            "rgb_mae": float(np.abs(rgb - ref[ROI][..., :3]).mean())}


def validate(samples, rebake):
    for mode in ASSETS:
        bake(rebake, mode)
    device = f.Device(type=f.DeviceType.D3D12)
    app = f.Testbed(width=1024, height=640, create_window=False, device=device)
    app.load_scene(SCENE)
    preview(app)
    refs = mesh_reference(app, samples)
    graph = app.create_render_graph("Groove material")
    gp = setup(graph)
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    report = {"width": W, "height": H, "spp": samples, "views": {}}
    for key, ref in refs.items():
        report["views"][key] = {"mesh": record(key + "-mesh", ref, ref)}
    active_mode = "surface"
    for case, (mode, lod, material) in CASES.items():
        options = dict(sdfLOD=lod, sdfMaterialMode=material, seed=45157)
        if mode != active_mode:
            options["sdfFile"] = str(ASSETS[mode])
            active_mode = mode
        gp.set_properties(options)
        for key, slope in VIEWS.items():
            view(app, slope)
            ref = refs[key]
            stats = report["views"][key]
            graph.get_pass("Accumulate").reset()
            contrast = []
            for frame in range(samples):
                app.frame()
                single = graph.get_output("GPIS.color").to_numpy()
                if frame == 0 and key == "top":
                    display(case + "-single", single)
                hits = single[ROI]
                contrast.append((hits[..., 0] - hits[..., 2])[hits[..., 3] > 0])
            image = graph.get_output("Accumulate.output").to_numpy().astype(np.float64)
            stats[case] = record(key + "-" + case, image, ref)
            stats[case]["hit_r_minus_b_std"] = float(np.std(np.concatenate(contrast)))
            print(case, key, np.round(stats[case]["mean_rgb"], 5).tolist(), flush=True)
    # A constant half-red material passes the top view alone. Compare the
    # red-channel response to tilting the camera with the triangle reference.
    left, right = report["views"]["left"], report["views"]["right"]
    response = {k: left[k]["mean_rgb"][0] - right[k]["mean_rgb"][0] for k in left}
    report["red_view_contrast"] = response
    data = json.dumps(report, indent=2)
    (OUT / "metrics.json").write_text(data + "\n", encoding="utf8")
    template = (HERE / "Compare.html.in").read_text(encoding="utf8")
    (OUT / "compare.html").write_text(template.replace("__REPORT__", data), encoding="utf8")
    top = report["views"]["top"]
    for case in ("mesh", *CASES):
        np.testing.assert_allclose(top[case]["mean_rgb"], [.5, 0., .5], atol=.025)
    assert top["mean"]["hit_r_minus_b_std"] < .01
    for mode in ("gradient", "coupled"):
        assert top[mode]["hit_r_minus_b_std"] > top["acf"]["hit_r_minus_b_std"]
        assert abs(response[mode] - response["mesh"]) < .5 * abs(response["acf"] - response["mesh"])
        for view_stats in (left, right):
            assert view_stats[mode]["rgb_mae"] < view_stats["acf"]["rgb_mae"]
    for key, expected_red in (("left", .75), ("right", .25)):
        for case in ("mesh", "fine"):
            np.testing.assert_allclose(report["views"][key][case]["mean_rgb"][0], expected_red, atol=.025)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--rebake", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0 or args.samples % 256:
        parser.error("Use complete rounds of 256 stratified mesh samples")
    validate(args.samples, args.rebake)
