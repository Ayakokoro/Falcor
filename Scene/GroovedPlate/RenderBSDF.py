"""Load in Mogwai to render the V-grooves with a joint base color / roughness / metallic GP."""
from pathlib import Path
import sys

import falcor as f
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from Generate import SWATCHES, write_png


SCENE = HERE / "GroovedPlate.pyscene"
OUT = HERE.parents[1] / "build" / "GroovedPlate" / "bsdf"
# Blue left slopes are smooth metal. Red right slopes are rough dielectric.
RM = [(61, 255), (194, 0), (128, 0)]
# The same eight swatches on both slopes isolate material covariance.
STRIPES = [
    (65, 118, 209, 62, 197), (194, 194, 84, 151, 44),
    (217, 132, 135, 183, 60), (109, 172, 122, 114, 144),
    (90, 100, 172, 120, 163), (184, 91, 92, 204, 103),
    (140, 195, 145, 171, 92), (118, 149, 195, 83, 128),
]
SEED = 45157


def atlas(stripes):
    if stripes:
        # Top patches span 4% of U. Along the 1.2-unit plate fit 15 periods
        # of 8 colors, one complete period per 0.08-unit coarse cell.
        row = np.tile(np.repeat(np.array(STRIPES, np.uint8), 5, axis=0), (15 * 25, 1))
        row[2 * len(row) // 3:] = (*SWATCHES[2], *RM[2])
        return row
    return np.repeat(np.array([(*a, *b) for a, b in zip(SWATCHES, RM)], np.uint8), 16, axis=0)


def bake(force=False, stripes=False):
    tag = "stripes" if stripes else "grooves"
    asset = OUT / (tag + ".vdb")
    mesh = HERE / "GroovedPlate.obj"
    sources = [mesh, mesh.with_suffix(".mtl"), HERE / "Generate.py", Path(__file__)]
    if not force and asset.exists() and all(p.stat().st_mtime <= asset.stat().st_mtime for p in sources):
        return asset
    OUT.mkdir(parents=True, exist_ok=True)
    row = atlas(stripes)

    def texture(name, data):
        path = OUT / f"{tag}-{name}.png"
        if data.ndim == 1:
            data = np.repeat(data[:, None], 3, axis=1)
        write_png(path, np.tile(data, (4, 1, 1)))
        return path

    print("Baking", asset, flush=True)
    n = 105 if stripes else 313
    f.bake_mesh_sdf(mesh, asset, n, material=True, material_resolution=n - 1, samples_per_cell=128,
                    albedo=texture("albedo", row[:, :3]), roughness_map=texture("roughness", row[:, 3]),
                    metallic_map=texture("metallic", row[:, 4]), material_noise=True,
                    fit_lod=True, coarse_resolution=27, coarse_material_resolution=26, fine_amplitude=0.,
                    moment_fit="surface")
    return asset


def settings(asset):
    return {
        "sdfFile": str(asset), "sdfLOD": "filtered", "sdfDirectionalKernel": True,
        "sdfBSDF": "auto", "sdfMaterialMode": "stochastic", "seed": SEED,
        "sdfSunEnabled": True, "sdfSunDirection": f.float3(.9, 1, 0),
        "sdfSunIrradiance": f.float3(1.), "sdfSunSkyScale": .1,
    }


if "m" in globals():
    graph = f.RenderGraph("GrooveBSDF")
    graph.create_pass("GPIS", "LatticeGPISPass", settings(bake()))
    graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("GPIS.color", "Accumulate.input")
    graph.mark_output("Accumulate.output")
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(SCENE))
