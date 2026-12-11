"""Open in Mogwai to compare the baked mountain at a fixed LOD.

The first load bakes Ridge.obj into build/gpis-bakes. In the Mogwai console,
call set_mountain_lod("fine"), set_mountain_lod("meanOnly"), or
set_mountain_lod("filtered") to inspect the same view and lighting.
"""

import hashlib
from pathlib import Path
from runpy import run_path

import falcor


scene_dir = Path(__file__).resolve().parent
repo = scene_dir.parents[1]
mesh = scene_dir / "Ridge.obj"


def prepare_mountain_bake(fine_voxel_size=0.0125, sigma=0.004, ell=0.055):
    # Include the bake format/algorithm version and all parameters in the cache key.
    signature = (3, fine_voxel_size, sigma, ell, 0.5, 3.0)
    digest = hashlib.sha256(repr(signature).encode("ascii"))
    with mesh.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    cache = repo / "build" / "gpis-bakes"
    cache.mkdir(parents=True, exist_ok=True)
    asset = cache / f"ridge-gpis-{digest.hexdigest()[:20]}.vdb"
    if not asset.is_file():
        falcor.bake_mountain_gpis(str(mesh), str(asset), fine_voxel_size, sigma, ell, 0.5, 3.0)
    return asset


def set_mountain_lod(lod):
    m.getGraph("LatticeGPIS").get_pass("GPIS").set_properties({"mountainLOD": lod})


if "m" in globals():
    make_graph = run_path(str(repo / "scripts" / "LatticeGPIS.py"))["render_graph_LatticeGPIS"]
    graph = make_graph(
        kernelMode="spatial",
        meshFile=str(mesh),
        mountainGPISFile=str(prepare_mountain_bake()),
        mountainLOD="filtered",
        fieldBandSigma=0.0,
    )
    m.addGraph(graph)
    m.setActiveGraph(graph)
    m.loadScene(str(scene_dir / "MountainCloud.pyscene"))
    m.scene.camera.position = falcor.float3(0.5, 1.4, 1.8)
    m.scene.camera.target = falcor.float3(0.0, 1.08, 0.0)
