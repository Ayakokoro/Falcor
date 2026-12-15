"""GPU control for the signed kernel, independent of the Checkerboards fit.

Two narrow minima in vacuum are eight voxels apart. Change only the sign of
the mixing angle in the rear sheet. No local statistic can detect this flip.
"""
import json
from math import asin, pi

import numpy as np

from BakeGPIS import OUT, publish
from RenderGPIS import f, SCENE


WORK = OUT/"signed-layers"
RES, SPP = 64, 128


def pack(name, a, b, include_phase=True):
    work = WORK/name
    variant = "signed" if include_phase else "joint"
    base, folder = work/"base", work/variant
    base.mkdir(parents=True, exist_ok=True)
    folder.mkdir(exist_ok=True)
    n, h = 17, .1
    shape = (n,)*3
    info = dict(shape=shape, voxel_size=h, origin=[-8*h]*3)
    (base/"field.json").write_text(json.dumps(info))
    np.full((n-1, n-1, n-1, 3), .5, "<f4").tofile(base/"albedo.f32")
    mu, sd, phase = np.full(shape, h, "<f4"), np.zeros(shape, "<f4"), np.zeros(shape, "<f4")
    for z, weight in ((12, a), (4, b)):
        # Only the center has random geometry. At adjacent nodes the
        # deterministic positive mean forces a return to vacuum.
        mu[z], sd[z] = 0., .05*h
        phase[z-1:z+2] = asin(weight)
    for key, x in (("mean", mu), ("sigma", sd), ("phase", phase)):
        if key != "phase" or include_phase:
            x.tofile(folder/(key+".f32"))
    publish(work, [variant])
    return work/(variant+".vdb")


def capture(app, path, label, macro):
    graph = app.create_render_graph(label)
    settings = dict(sdfFile=str(path), sdfPrimaryAlbedo=True, sdfGroundEnabled=False, seed=689913)
    if macro:
        graph.create_pass("GPIS", "MacrofacetGPISPass",
                          dict(**settings, tracking="integral", phase="lambert", vdbStepsPerCell=64))
    else:
        graph.create_pass("GPIS", "LatticeGPISPass", dict(**settings, sdfLOD="filtered", sdfMaterialMode="mean"))
    graph.create_pass("Acc", "AccumulatePass", dict(precisionMode="Single"))
    graph.add_edge("GPIS.color", "Acc.input")
    graph.mark_output("Acc.output")
    app.render_graph = graph
    app.frame()
    graph.get_pass("Acc").reset()
    for _ in range(SPP):
        app.frame()
    rgba = graph.get_output("Acc.output").to_numpy().reshape(RES, RES, 4)
    return (1.-rgba[..., 3]).copy()


def main():
    app = f.Testbed(width=RES, height=RES, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE, build_flags=f.SceneBuilderFlags.RTDontMergeStatic)
    cam = app.scene.camera
    cam.position, cam.target = f.float3(0., 0., 2.), f.float3(0.)
    cam.focalLength, cam.aspectRatio = 80., 1.
    result = dict(resolution=RES, samples=SPP, cases={})
    values = {}
    for name, a, b in [("legacy", 0., 0.), ("zero", 0., 0.), ("same", .9, .9), ("opposite", .9, -.9)]:
        asset = pack(name, a, b, name != "legacy")
        row = dict(a=a, b=b, two_point_limit=.25+asin(a*b)/(2*pi))
        for method in ("lattice", "macro"):
            image = capture(app, asset, method+name, method == "macro")
            values[method, name] = image
            row[method] = float(image.mean())
        result["cases"][name] = row
        print(name, row, flush=True)
    for method in ("lattice", "macro"):
        np.testing.assert_allclose(values[method, "legacy"], values[method, "zero"], atol=1./SPP)
    np.testing.assert_array_equal(values["macro", "same"], values["macro", "opposite"])
    for row in result["cases"].values():
        # The analytic limit treats each entire sheet as one threshold.
        if abs(row["two_point_limit"]-row["lattice"]) > .01 or abs(row["macro"]-.25) > .01:
            raise ValueError(f"Unexpected transmission {row}")
    (WORK/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
