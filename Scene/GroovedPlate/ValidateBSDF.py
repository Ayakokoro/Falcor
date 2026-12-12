"""Compare direct GGX reflection on the mesh, fine GPIS and filtered GPIS."""
import argparse
import json
import math

import falcor as f
import numpy as np

from RenderBSDF import HERE, SCENE, OUT, RM, SEED, atlas, bake, settings
from Validate import W, H, display, splat, view

# All lights have |Lx| < Ly. The 45-degree top slopes cannot shadow each
# other along those directions. The reference needs only primary mesh hits.
VIEWS = {"top": (0., .9), "red": (-.9, -.9), "blue": (.9, .9), "away": (.9, -.9)}
ROI = np.s_[5:15, 9:23]  # away from side walls in every view
MODES = {"fine": ("fine", "stochastic"), "mean": ("filtered", "mean"),
         "coupled": ("filtered", "coupled"), "stochastic": ("filtered", "stochastic")}


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def texture(stripes):
    raw = atlas(stripes).astype(np.float64) / 255.
    rgb = raw[:, :3]
    raw[:, :3] = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
    return raw


def projected_ggx(params, n, v, slope):
    # Independent double precision evaluation of the direct-light integrand.
    l = normalize(np.array([slope, 1., 0.]))
    h = normalize(v + l)
    dot = lambda a, b: np.clip(np.sum(a * b, axis=-1, keepdims=True), 0., 1.)
    nv, nl, nh = dot(n, v), dot(n, l), dot(n, h)
    color, rough, metal = params[:, :3], params[:, 3:4], params[:, 4:5]
    a2 = np.maximum(.0064, rough**2)**2
    f0 = .04 * (1. - metal) + color * metal
    fresnel = lambda x: f0 + (1. - f0) * (1. - x)**5
    diffuse = color*(1. - metal)*(1. - fresnel(nv))*(1. - fresnel(nl))*nl/np.pi
    D = a2 / (np.pi*(1. + (a2 - 1.)*nh*nh)**2)
    # Height-correlated Smith G / (4 Nv), with the Nl factor already applied.
    root = lambda x: np.sqrt(a2 + (1. - a2)*x*x)
    visibility = .5 * nl / np.maximum(nl*root(nv) + nv*root(nl), 1.e-12)
    return np.where(np.minimum(nl, nv) > 1.e-6, diffuse + D*visibility*fresnel(dot(v, h)), 0.)


def reference(app, samples):
    graph = app.create_render_graph("Mesh reference")
    graph.create_pass("Mesh", "GBufferRT", {"samplePattern": "Stratified", "sampleCount": 256})
    for channel in ("posW", "faceNormalW", "texC"):
        graph.mark_output("Mesh." + channel)
    app.render_graph = graph
    images = {key: np.zeros((H, W, 4)) for key in VIEWS}
    uniform = np.zeros((H, W, 4))
    colors = texture(False)
    for slope in dict.fromkeys(v[0] for v in VIEWS.values()):
        view(app, slope)
        camera = normalize(np.array([slope, 1., 0.])) * 100.
        for _ in range(samples):
            app.frame()
            pos = graph.get_output("Mesh.posW").to_numpy()
            mask = pos[..., 3] > 0.
            n = graph.get_output("Mesh.faceNormalW").to_numpy()[mask, :3].astype(np.float64)
            u = graph.get_output("Mesh.texC").to_numpy()[mask, 0]
            params = colors[(u * len(colors)).astype(int)]
            v = normalize(camera - pos[mask, :3])
            for key, (s, light) in VIEWS.items():
                if s != slope:
                    continue
                rgba = np.zeros_like(pos)
                rgba[mask, :3] = projected_ggx(params, n, v, light)
                rgba[..., 3] = mask
                splat(images[key], pos, rgba, slope)
                if key == "blue":
                    # Interior coarse cells contain equal areas of both colors.
                    constant = np.tile([.5, 0., .5, RM[0][0]/255., 1.], (len(n), 1))
                    rgba[mask, :3] = projected_ggx(constant, n, v, light)
                    splat(uniform, pos, rgba, slope)
    return {key: image[..., :3] / samples for key, image in images.items()}, uniform[..., :3] / samples


def frames(app, graph, gp, options, samples):
    gp.set_properties({"seed": SEED, **options})
    buf = np.empty((samples, H, W, 4), dtype=np.float32)
    for dst in buf:
        app.frame()
        dst[:] = graph.get_output("GPIS.color").to_numpy()
    if not np.isfinite(buf).all():
        raise ValueError(f"Nonfinite samples for {options}")
    return buf


def record(key, mode, image, ref):
    if image.min() < -1.e-5 or image[ROI].max() <= 0:
        raise ValueError(f"Invalid radiance {key} {mode}")
    # Use a single display transform for the entire set. All metrics are linear HDR.
    display(key + "-" + mode, 2. * image / (1. + 2. * image), OUT)
    np.save(OUT / f"{key}-{mode}.npy", image)
    stats = {"mean_rgb": image[ROI].mean((0, 1)).tolist(),
             "mae": float(np.abs(image[ROI] - ref[ROI]).mean())}
    print(key, mode, np.round(stats["mean_rgb"], 5), "MAE", round(stats["mae"], 5), flush=True)
    return stats


def material_check(app, graph, gp, stripes, samples):
    # Evaluate the entire five-channel logit covariance, including both RGB/RM
    # cross blocks, for a uniform draw from one bilinearly filtered period.
    view(app, 0.)
    gp.set_properties({"sdfFile": str(stripes), "sdfLOD": "filtered", "sdfPrimaryDistance": True, "sdfBSDF": "auto"})
    row = texture(True)[:40]
    t = np.arange(65536)*len(row)/65536
    i = t.astype(int)
    x = (t - i)[:, None]
    target = row[i]*(1. - x) + row[(i+1) % len(row)]*x

    def cov(data):
        data = np.clip(data, 1.e-5, 1.-1.e-5)
        return np.cov(np.log(data/(1.-data)).T, bias=True)

    matrix = cov(target)
    out = {"target_cov": matrix.tolist()}
    depth = None
    for mode in ("coupled", "stochastic"):
        gp.set_properties({"sdfMaterialMode": mode})
        rgb, rm = [frames(app, graph, gp, {"sdfPrimaryRM": flag}, samples) for flag in (False, True)]
        if depth is None:
            depth = rgb[..., 3]
        np.testing.assert_array_equal(depth, rgb[..., 3])
        np.testing.assert_array_equal(depth, rm[..., 3])
        patch = (slice(None), *ROI)
        hit = depth[patch] > 0
        if hit.mean() < .99:
            raise ValueError("Unexpected holes in material test")
        data = np.concatenate([rgb[patch][hit, :3], rm[patch][hit, :2]], axis=-1).astype(np.float64)
        sigma = cov(data)
        err = np.linalg.norm(sigma - matrix) / np.linalg.norm(matrix)
        cross = np.linalg.norm((sigma - matrix)[:3, 3:]) / np.linalg.norm(matrix[:3, 3:])
        out[mode] = {"cov": sigma.tolist(), "relative_error": float(err), "cross_error": float(cross)}
        print("5D", mode, "relative", round(err, 5), "RGB/RM cross", round(cross, 5), flush=True)
    return out


def validate(samples, rebake):
    asset = bake(rebake)
    stripes = bake(rebake, stripes=True)
    app = f.Testbed(width=W, height=H, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    refs, uniform = reference(app, samples)
    graph = app.create_render_graph("GPIS BSDF")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {**settings(asset), "sdfSunSkyScale": 0., "sdfDirectOnly": True})
    graph.mark_output("GPIS.color")
    app.render_graph = graph

    report = {"spp": samples, "views": {}}
    for key, (slope, light) in VIEWS.items():
        report["views"][key] = {"mesh": record(key, "mesh", refs[key], refs[key])}
    for mode, (lod, material) in MODES.items():
        for key, (slope, light) in VIEWS.items():
            view(app, slope)
            buf = frames(app, graph, gp, {"sdfSunDirection": f.float3(light, 1, 0), "sdfLOD": lod,
                                          "sdfMaterialMode": material}, samples)
            image = buf[..., :3].mean(0, dtype=np.float64)
            report["views"][key][mode] = record(key, mode, image, refs[key])
    # Hold the BSDF fixed across both slopes to isolate the effect of coarse geometry.
    view(app, .9)
    constant = {"sdfSunDirection": f.float3(.9, 1., 0.), "sdfBSDF": "ggxFixed",
                "sdfMaterialMode": "mean", "sdfMetallic": 1., "sdfRoughness": RM[0][0]/255.}
    colors = frames(app, graph, gp, {**constant, "sdfPrimaryAlbedo": True}, 8)
    np.testing.assert_allclose(colors[(slice(None), *ROI)][..., :3].mean((0, 1, 2)), [.5, 0., .5], atol=.001)
    flat = frames(app, graph, gp, {"sdfPrimaryAlbedo": False}, samples)
    report["uniform_blue"] = {"mesh": float(uniform[ROI][..., 2].mean()),
                              "filtered": float(flat[(slice(None), *ROI)][..., 2].mean())}
    print("Uniform metal, blue response", report["uniform_blue"], flush=True)
    view(app, 0.)
    gp.set_properties({"sdfDirectOnly": False, "sdfSunSkyScale": .1, "sdfMaterialMode": "stochastic"})
    auto = frames(app, graph, gp, {"sdfBSDF": "auto"}, 32)
    np.testing.assert_array_equal(auto, frames(app, graph, gp, {"sdfBSDF": "ggx"}, 32))
    other = frames(app, graph, gp, {"sdfBSDF": "lambert"}, 32)
    assert np.mean(np.abs(auto-other)) > .001
    fixed = frames(app, graph, gp, {"sdfBSDF": "ggxFixed", "sdfRoughness": .35, "sdfMetallic": .7,
                                    "sdfPrimaryRM": True}, 4)
    np.testing.assert_allclose(fixed[(slice(None), *ROI)][..., 0], .35, atol=1.e-6)
    np.testing.assert_allclose(fixed[(slice(None), *ROI)][..., 1], .7, atol=1.e-6)
    report["material_spp"] = min(512, samples)
    report["material"] = material_check(app, graph, gp, stripes, report["material_spp"])
    data = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "metrics.json").write_text(data + "\n", encoding="utf8")
    template = (HERE / "BSDFCompare.html.in").read_text(encoding="utf8")
    (OUT / "compare.html").write_text(template.replace("__REPORT__", data), encoding="utf8")
    assert report["material"]["stochastic"]["relative_error"] < .12
    assert report["material"]["stochastic"]["cross_error"] < .12
    for row in report["views"].values():
        # The fine deterministic SDF should reproduce both dark and specular views.
        assert row["fine"]["mae"] < .003 + .05 * np.mean(row["mesh"]["mean_rgb"])
    for mode in ("mesh", "fine", "stochastic"):
        blue = report["views"]["blue"][mode]["mean_rgb"][2]
        away = report["views"]["away"][mode]["mean_rgb"][2]
        assert blue > away
    print("Passed", OUT / "compare.html", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--rebake", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0 or args.samples % 256:
        parser.error("Use complete rounds of 256 stratified mesh samples")
    validate(args.samples, args.rebake)
