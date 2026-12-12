"""Load in Mogwai at 32 x 20 to inspect the filtered first-hit albedo."""
from pathlib import Path

import falcor as f


HERE = Path(__file__).resolve().parent
SCENE = HERE / "GroovedPlate.pyscene"
OUT = HERE.parents[1] / "build" / "GroovedPlate"
ASSETS = {mode: OUT / f"plate-{mode}.vdb" for mode in ("acf", "gradient", "surface")}
ASSET = ASSETS["surface"]


def bake(force=False, mode="surface"):
    asset = ASSETS[mode]
    mesh = HERE / "GroovedPlate.obj"
    sources = (mesh, mesh.with_suffix(".mtl"), HERE / "Albedo.png", Path(__file__))
    if force or not asset.exists() or any(src.stat().st_mtime > asset.stat().st_mtime for src in sources):
        OUT.mkdir(parents=True, exist_ok=True)
        print(f"Baking {asset.name}", flush=True)
        f.bake_mesh_sdf(mesh, asset, 313, material=True, material_resolution=312, samples_per_cell=128,
                        fit_lod=True, coarse_resolution=27, coarse_material_resolution=26, fine_amplitude=0.,
                        moment_fit="none" if mode == "acf" else mode)


def setup(graph):
    gp = graph.create_pass("GPIS", "LatticeGPISPass", {
        "sdfFile": str(ASSET), "sdfLOD": "filtered", "sdfMaterialMode": "coupled",
        "sdfPrimaryAlbedo": True, "sdfDirectionalKernel": True, "seed": 45157,
    })
    graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("GPIS.color", "Accumulate.input")
    graph.mark_output("Accumulate.output")
    return gp


if "m" in globals():
    bake()
    graph = f.RenderGraph("GroovedPlate")
    setup(graph)
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE))
