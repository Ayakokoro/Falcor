"""Bake the two-layer fixture and compare the rendered first-hit albedo to direct triangle tracing.

Run in an environment with Falcor's Python bindings and NumPy. Use --baker for a non-default build.
Each case writes a display-encoded PNG. All reported albedos and errors use linear RGB.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import zlib

import falcor as f
import numpy as np


SCENE = Path(__file__).resolve().parent
ROOT = SCENE.parents[1]
MESH = SCENE / "PerforatedLayers.obj"
FRONT, REAR = [((code / 255 + 0.055) / 1.055) ** 2.4 for code in (243, 89)]


def surface_reference():
    vertices, uvs = [], []
    area = np.zeros(2)
    directed_edges = Counter()
    for line in MESH.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append(np.array(fields[1:], dtype=float))
        elif fields[0] == "vt":
            uvs.append(float(fields[1]))
        elif fields[0] == "f":
            vi, ti = zip(*(tuple(int(s) - 1 for s in field.split("/")) for field in fields[1:]))
            a, b, c = (vertices[i] for i in vi)
            sides = [uvs[i] > 0.5 for i in ti]
            assert len(set(sides)) == 1
            area[int(sides[0])] += 0.5 * np.linalg.norm(np.cross(b-a, c-a))
            for i, j in zip(vi, vi[1:] + vi[:1]):
                directed_edges[sides[0], i, j] += 1
    assert all(n == 1 and directed_edges[layer, j, i] == 1 for (layer, i, j), n in directed_edges.items())
    assert np.allclose(area, 88.0 / 9.0, rtol=1.e-8)
    return area, float(area @ [FRONT, REAR] / area.sum())


def write_image(path, rgb, hit):
    image = np.where(hit[..., None], rgb, 0.025)
    srgb = np.where(image <= 0.0031308, 12.92 * image, 1.055 * np.maximum(0., image) ** (1 / 2.4) - 0.055)
    pixels = np.uint8(np.clip(srgb, 0, 1) * 255 + 0.5)
    h, w = hit.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row.tobytes() for row in pixels), 9))
                     + chunk(b"IEND", b""))


def interior(mask, radius=3):
    side = radius * 2 + 1
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(mask, radius), (side, side))
    return windows.all(axis=(-2, -1))


def bake(baker, output, n, material_resolution=None, layer_axis=None):
    command = [str(baker), str(MESH), str(output), "--resolution", str(n)]
    if material_resolution is not None:
        command.extend(["--material", "--material-resolution", str(material_resolution), "--samples-per-cell", "1024"])
    if layer_axis:
        command.extend(["--material-layer-axis", layer_axis])
    subprocess.run(command, check=True)


def trace_mesh_reference(app):
    ref = app.create_render_graph("Triangle first hits")
    ref.create_pass("Mesh", "GBufferRT", {})
    ref.mark_output("Mesh.posW")
    ref.mark_output("Mesh.diffuseOpacity")
    app.render_graph = ref
    app.load_scene(SCENE / "PerforatedLayers.pyscene")
    app.scene.camera.aspectRatio = 1.0
    app.frame()
    pos = ref.get_output("Mesh.posW").to_numpy().copy()
    albedo = ref.get_output("Mesh.diffuseOpacity").to_numpy()[..., :3].copy()
    return pos, albedo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/material-layers")
    parser.add_argument("--baker", type=Path, default=ROOT / "build/windows-vs2022/bin/Release/MeshSDFBake.exe")
    parser.add_argument("--api", choices=["D3D12", "Vulkan"], default="D3D12")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    assets = {}
    for name, m, axis in [("plain", None, None), ("shared", 1, None), ("layered", 1, "z"), ("local", 16, None)]:
        assets[name] = output / f"perforated-{name}.vdb"
        bake(args.baker, assets[name], 65, m, axis)

    device = f.Device(type=getattr(f.DeviceType, args.api))
    app = f.Testbed(width=192, height=192, create_window=False, device=device)
    pos, reference = trace_mesh_reference(app)
    hit = pos[..., 3] > 0.5
    front = hit & (pos[..., 2] > 0)
    rear = hit & ~front
    core_front, core_rear = interior(front), interior(rear)
    area, area_mean = surface_reference()
    ideal_first_hit = 0.8 * FRONT + 0.2 * REAR
    report = {
        "backend": args.api, "geometry_resolution": 65, "image_size": [192, 192],
        "reference": {"linear_atlas_front_rear": [FRONT, REAR], "triangle_surface_areas": area.tolist(),
                      "area_mean": area_mean, "orthographic_first_hit_mean": ideal_first_hit,
                      "front_pixels": int(front.sum()), "rear_pixels": int(rear.sum()),
                      "observed_rear_fraction": float(rear.sum() / hit.sum()),
                      "triangle_front_mean": float(reference[front].mean()), "triangle_rear_mean": float(reference[rear].mean()),
                      "triangle_first_hit_mean": float(reference[hit].mean())},
        "cases": {},
    }
    assert abs(rear.sum() / hit.sum() - .2) < .014
    assert abs(reference[hit].mean() - ideal_first_hit) < .012
    write_image(output / "triangles.png", reference, hit)

    graph = app.create_render_graph("Material GPIS")
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "sdfFile": str(assets["plain"]), "amplitude": 0.0, "correlationLength": .045,
    })
    graph.mark_output("GPIS.color")
    app.render_graph = graph

    def render(**settings):
        gp.set_properties(dict(seed=92041, **settings))
        app.frame()
        image = graph.get_output("GPIS.color").to_numpy().copy()
        if not np.isfinite(image).all():
            raise RuntimeError(f"Non-finite render in {settings}")
        return image

    old = render(sdfMaterialMode="legacy", sdfPrimaryAlbedo=False)
    assert np.array_equal(old, render(sdfMaterialMode="auto"))
    images = {}
    for label, asset, mode, amplitude in [
        ("shared_mean", "shared", "mean", 0.), ("shared_coupled", "shared", "coupled", 0.),
        ("layered_coupled", "layered", "coupled", 0.), ("local_mean", "local", "mean", 0.),
        ("local_coupled", "local", "coupled", 0.), ("layered_rough", "layered", "coupled", .006),
        ("shared_rough", "shared", "coupled", .006),
    ]:
        image = render(sdfFile=str(assets[asset]), sdfMaterialMode=mode, sdfPrimaryAlbedo=True, amplitude=amplitude)
        rgb, coverage = image[..., :3], image[..., 3] > .5
        if not np.all((rgb[coverage] >= 0) & (rgb[coverage] <= 1)) or not np.all(image[~coverage, 3] == 0):
            raise RuntimeError(f"Expected bounded albedo and zero miss alpha in {label}")
        assert (coverage & hit).sum() / hit.sum() > .97
        images[label] = image
        report["cases"][label] = {
            "hit_pixels": int(coverage.sum()), "first_hit_mean": float(rgb[coverage].mean()),
            "front_core_mean": float(rgb[core_front & coverage].mean()), "rear_core_mean": float(rgb[core_rear & coverage].mean()),
            "triangle_mae_on_common_hits": float(np.abs(rgb - reference)[coverage & hit].mean()),
        }
        write_image(output / f"{label}.png", rgb, coverage)

    auto = render(sdfFile=str(assets["local"]), sdfMaterialMode="auto", amplitude=0.)
    assert np.array_equal(auto, images["local_coupled"])
    report["rough_vs_zero_amplitude"] = {"amplitude": .006, "correlation_length": .045}
    for case in ("layered", "shared"):
        rough = images[f"{case}_rough"]
        exact = images[f"{case}_coupled"]
        common = (rough[..., 3] == 1) & (exact[..., 3] == 1) & (core_front | core_rear)
        movement = np.abs(rough[..., 0] - exact[..., 0])[common]
        percentiles = np.percentile(movement, [50, 95])
        report["rough_vs_zero_amplitude"][f"{case}_core_albedo_change_p50_p95"] = percentiles.tolist()
        assert (percentiles > 1.e-5).all()

    shaded = render(sdfFile=str(assets["layered"]), sdfMaterialMode="coupled", sdfPrimaryAlbedo=False, amplitude=.006)
    legacy_shaded = render(sdfMaterialMode="legacy")
    report["standard_shading"] = {
        "mean_rgb_on_mesh": shaded[..., :3][hit].mean(axis=0).tolist(),
        "mae_vs_legacy_on_mesh": float(np.abs(shaded[..., :3] - legacy_shaded[..., :3])[hit].mean()),
    }
    assert report["standard_shading"]["mae_vs_legacy_on_mesh"] > 1.e-4
    write_image(output / "layered_shaded.png", shaded[..., :3], np.ones_like(hit))
    assert np.array_equal(old, render(sdfFile=str(assets["plain"]), sdfMaterialMode="auto", amplitude=0.0))
    cases = report["cases"]
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert abs(cases["shared_mean"]["first_hit_mean"] - area_mean) < .01
    assert abs(cases["shared_mean"]["rear_core_mean"] - cases["shared_mean"]["front_core_mean"]) < .01
    for label in ("local_mean", "local_coupled"):
        assert abs(cases[label]["first_hit_mean"] - ideal_first_hit) < .025
        assert abs(cases[label]["front_core_mean"] - FRONT) < .02
        assert abs(cases[label]["rear_core_mean"] - REAR) < .02
    assert cases["layered_coupled"]["triangle_mae_on_common_hits"] < .5 * cases["shared_coupled"]["triangle_mae_on_common_hits"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
