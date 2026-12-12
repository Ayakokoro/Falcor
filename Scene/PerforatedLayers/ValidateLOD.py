"""Bake one two-level material GPIS and measure first intersections with paired seeds.

Run with Falcor's Release Python bindings and NumPy. Each image uses linear RGB,
with first-hit distance in alpha and -1 for a miss. The two plates lie on opposite
sides of z=0, so depth classifies the hit independently of predicted albedo.
"""

import argparse
import json
from pathlib import Path
import subprocess

import falcor as f
import numpy as np

from ValidateMaterial import MESH, ROOT, FRONT, REAR, interior, trace_mesh_reference, write_image


def bake_lod(baker, target, nodes, material_cells):
    subprocess.run([str(baker), str(MESH), str(target), "--resolution", str(nodes),
                    "--material", "--material-resolution", str(material_cells), "--samples-per-cell", "64",
                    "--fit-lod", "--fine-amplitude", ".002", "--fine-correlation-length", ".045"], check=True)


def measure(frames, ref_hit, ref_rear, front_interior):
    rgb, depth = frames[..., :3], frames[..., 3]
    hit = depth >= 0.
    # The camera is at (0,0,100), the plates are separated by z=0. In this
    # narrow FOV, ray distance to that plane differs from 100 by <0.02 world units.
    if np.any((depth[hit] > 99.98) & (depth[hit] < 100.02)):
        raise AssertionError("Hit distance overlaps the layer classification boundary")
    if np.any(depth[~hit] != -1) or np.any((rgb[hit] < 0) | (rgb[hit] > 1)):
        raise AssertionError("Invalid hit diagnostics")
    front = hit & (depth < 100.)
    rear = hit & ~front
    coverage = hit.mean(axis=0)
    colors = np.where(hit[..., None], rgb, .025).mean(axis=0)
    stable_front = front_interior & front.all(axis=0)
    assert stable_front.any() and front.any() and rear.any()
    return {
        "hit_samples": int(hit.sum()), "front_samples": int(front.sum()), "rear_samples": int(rear.sum()),
        "image_coverage": float(hit.mean()), "rear_fraction_of_hits": float(rear.sum() / hit.sum()),
        "rear_fractions_by_seed": (rear.sum(axis=(1, 2)) / hit.sum(axis=(1, 2))).tolist(),
        "front_albedo": float(rgb[front].mean()), "rear_albedo": float(rgb[rear].mean()),
        "first_hit_albedo": float(rgb[hit].mean()),
        "coverage_mae_vs_triangle": float(np.abs(coverage - ref_hit).mean()),
        "rear_probability_mae_vs_triangle": float(np.abs(rear.mean(axis=0) - ref_rear).mean()),
        "front_depth_p10_p50_p90": np.percentile(depth[front], [10, 50, 90]).tolist(),
        "rear_depth_p10_p50_p90": np.percentile(depth[rear], [10, 50, 90]).tolist(),
        "median_front_pixel_depth_sd": float(np.median(depth[:, stable_front].std(axis=0, ddof=1))),
    }, colors, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    parser.add_argument("--baker", type=Path, default=ROOT / "build/windows-vs2022/bin/Release/MeshSDFBake.exe")
    parser.add_argument("--output", type=Path, default=ROOT / "build/perforated-lod")
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("At least two seeds are required to estimate depth variance.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset = out / "perforated-fitted.vdb"
    bake_lod(args.baker, asset, 168, 16)
    seeds = [int(s) for s in np.random.default_rng(5149).choice(2 ** 31, args.samples, replace=False)]

    device = f.Device(type=getattr(f.DeviceType, args.api))
    app = f.Testbed(width=192, height=192, create_window=False, device=device)
    pos, ref_rgb = trace_mesh_reference(app)
    ref_hit = pos[..., 3] > .5
    ref_front = ref_hit & (pos[..., 2] > 0.)
    ref_rear = ref_hit & ~ref_front
    front_interior = interior(ref_front)
    ref_fraction = float(ref_rear.sum() / ref_hit.sum())
    assert abs(ref_fraction - .2) < .005
    write_image(out / "triangles.png", ref_rgb, ref_hit)

    graph = app.create_render_graph("Perforated geometry and material LOD")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "sdfFile": str(asset), "sdfLOD": "fine", "sdfMaterialMode": "coupled",
        "sdfPrimaryAlbedo": True, "sdfPrimaryDistance": True,
    })
    graph.mark_output("GPIS.color")
    app.render_graph = graph

    def render(seed, **kwargs):
        gp.set_properties(dict(seed=seed, **kwargs))
        app.frame()
        img = graph.get_output("GPIS.color").to_numpy().copy()
        assert np.isfinite(img).all()
        return img

    report = {
        "api": args.api, "fine_nodes": 168, "coarse_nodes": 85, "fine_material_cells": 16, "coarse_material_cells": 8,
        "fine_sigma": .002, "fine_ell": .045, "seeds": seeds,
        "triangle": {"rear_fraction_of_hits": ref_fraction, "image_coverage": float(ref_hit.mean()),
                     "front_albedo": float(ref_rgb[ref_front].mean()), "rear_albedo": float(ref_rgb[ref_rear].mean())},
        "levels": {},
    }
    single = {}
    for level in ("fine", "meanOnly", "filtered"):
        gp.set_properties({"sdfLOD": level})
        images = np.stack([render(seed) for seed in seeds])
        metrics, colors, coverage = measure(images, ref_hit, ref_rear, front_interior)
        report["levels"][level] = metrics
        assert abs(metrics["rear_fraction_of_hits"] - ref_fraction) < .025
        assert abs(metrics["front_albedo"] - FRONT) < .035 and abs(metrics["rear_albedo"] - REAR) < .035
        assert abs(metrics["image_coverage"] - ref_hit.mean()) < .025
        write_image(out / (level + ".png"), colors, coverage > 0)
        # Display only pixels where every seed hit the same plate. Across an
        # occlusion edge the two-layer depth jump dwarfs within-surface variations.
        depth = images[..., 3]
        same_layer = ((depth >= 0) & (depth < 100)).all(axis=0) | (depth >= 100).all(axis=0)
        sd = np.clip(depth.std(axis=0, ddof=1) / .004, 0., 1.)
        write_image(out / (level + "-depth-sd.png"), np.repeat(sd[..., None], 3, axis=2), same_layer)
        single[level] = images[0]
    d = report["levels"]
    assert d["fine"]["median_front_pixel_depth_sd"] > 1.e-4
    assert d["filtered"]["median_front_pixel_depth_sd"] > d["meanOnly"]["median_front_pixel_depth_sd"] + 1.e-4
    report["coarse_vs_fine"] = {}
    for level in ("meanOnly", "filtered"):
        delta = np.subtract(d[level]["rear_fractions_by_seed"], d["fine"]["rear_fractions_by_seed"])
        report["coarse_vs_fine"][level] = {
            "rear_fraction_paired_difference": float(delta.mean()),
            "rear_fraction_paired_standard_error": float(delta.std(ddof=1) / np.sqrt(len(delta))),
            "front_pixel_depth_sd_difference": d[level]["median_front_pixel_depth_sd"] - d["fine"]["median_front_pixel_depth_sd"],
        }

    # The scalar SDF was sampled on the same world-space domain at both levels.
    # Verify that moving the camera while staying in auto changes the selected field.
    s = seeds[0]
    auto_near = render(s, sdfLOD="auto")
    np.testing.assert_array_equal(auto_near, single["fine"])
    app.scene.camera.position = f.float3(0, 0, 240)
    auto_far = render(s)
    np.testing.assert_array_equal(auto_far, render(s, sdfLOD="filtered"))
    assert np.any(auto_far[..., 3] != render(s, sdfLOD="fine")[..., 3])
    app.scene.camera.position = f.float3(0, 0, 100)
    report["auto_near_far_matches"] = ["fine", "filtered"]

    shaded = render(s, sdfLOD="filtered", sdfPrimaryAlbedo=False, sdfPrimaryDistance=False)
    old_shading = render(s, sdfMaterialMode="legacy")
    lighting_difference = float(np.abs(shaded[..., :3] - old_shading[..., :3])[ref_hit].mean())
    assert lighting_difference > 1.e-4
    report["filtered_lit_material_vs_legacy_mae"] = lighting_difference
    write_image(out / "filtered-lit.png", shaded[..., :3], np.ones_like(ref_hit))

    # Two fine material cells along Z distinguish the closed plates. At the
    # coarse level there is one cell, whose area mean is shared by both layers.
    probe = out / "perforated-material-probe.vdb"
    bake_lod(args.baker, probe, 33, 2)
    gp.set_properties({"sdfFile": str(probe), "sdfMaterialMode": "mean", "sdfPrimaryAlbedo": True, "sdfPrimaryDistance": True})
    layer_colors = {}
    for level in ("fine", "meanOnly", "filtered"):
        img = render(s, sdfLOD=level)
        t = img[..., 3]
        layer_colors[level] = [float(img[..., 0][(t >= 0) & (t < 100)].mean()), float(img[..., 0][t >= 100].mean())]
    report["two_to_one_material_probe_front_rear"] = layer_colors
    np.testing.assert_allclose(layer_colors["fine"], [FRONT, REAR], atol=.035)
    for level in ("meanOnly", "filtered"):
        np.testing.assert_allclose(layer_colors[level], (FRONT + REAR) / 2., atol=.01)

    # A single coarse cell, no position term, with identical material coefficients
    # in both modes: only the shared sampled geometry can change its color.
    flat = render(s, sdfLOD="meanOnly", sdfMaterialMode="coupled")
    rough = render(s, sdfLOD="filtered")
    common = (front_interior | interior(ref_rear)) & (flat[..., 3] >= 0) & (rough[..., 3] >= 0)
    delta = np.abs(rough[..., 0] - flat[..., 0])[common]
    albedo_change = np.percentile(delta, [50, 95])
    report["single_coarse_cell_coupled_albedo_change_p50_p95"] = albedo_change.tolist()
    assert albedo_change[0] > 1.e-5

    # Drop back into the unversioned SDF path on the same render-pass instance.
    plain = out / "perforated-plain.vdb"
    f.bake_mesh_sdf(str(MESH), str(plain), 33, .02)
    legacy = render(s, sdfFile=str(plain), sdfLOD="fine", sdfMaterialMode="legacy",
                    sdfPrimaryAlbedo=False, sdfPrimaryDistance=False)
    np.testing.assert_array_equal(legacy, render(s, sdfLOD="auto", sdfMaterialMode="auto"))
    report["plain_auto_legacy_identical"] = True
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
