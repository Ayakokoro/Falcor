"""Load in Mogwai at 32 x 20 to inspect the filtered first-hit albedo."""
from pathlib import Path

import falcor as f


HERE = Path(__file__).resolve().parent
SCENE = HERE / "GroovedPlate.pyscene"
OUT = HERE.parents[1] / "build" / "GroovedPlate"
ASSETS = {mode: OUT / f"plate-{mode}.vdb" for mode in ("acf", "gradient", "surface")}
ASSET = ASSETS["surface"]
NOISE_DIR = OUT / "noise"


def bake(force=False, mode="surface", *, material_noise=False, albedo=None):
    asset = ASSETS[mode]
    if material_noise or albedo:
        tag = Path(albedo).stem if albedo else "original"
        suffix = "" if material_noise else "-control"
        asset = NOISE_DIR / f"plate-{mode}-{tag}{suffix}.vdb"
    mesh = HERE / "GroovedPlate.obj"
    sources = (mesh, mesh.with_suffix(".mtl"), Path(albedo) if albedo else HERE / "Albedo.png", Path(__file__))
    if force or not asset.exists() or any(src.stat().st_mtime > asset.stat().st_mtime for src in sources):
        asset.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baking {asset.name}", flush=True)
        f.bake_mesh_sdf(mesh, asset, 313, material=True, material_resolution=312, samples_per_cell=128,
                        fit_lod=True, coarse_resolution=27, coarse_material_resolution=26, fine_amplitude=0.,
                        moment_fit="none" if mode == "acf" else mode, material_noise=material_noise, albedo=albedo)
    return asset


def setup(graph, asset=ASSET, material_mode="coupled"):
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "sdfFile": str(asset), "sdfLOD": "filtered", "sdfMaterialMode": material_mode,
        "sdfPrimaryAlbedo": True, "sdfDirectionalKernel": True, "seed": 45157,
    })
    graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("GPIS.color", "Accumulate.input")
    graph.mark_output("Accumulate.output")
    return gp


if "m" in globals():
    asset = bake(material_noise=True)
    graph = f.RenderGraph("GroovedPlate")
    setup(graph, asset, "stochastic")
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE))
