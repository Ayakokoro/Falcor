"""Three glass towers in Mirror Court, viewed through the original GLB camera."""
import json
import math
from pathlib import Path
import runpy


RENDERER = "ours"  # "ours" or "pt"
BOUNCES = 3        # 0 for direct lighting
REPLACE = "west"   # "west": upper left, "south": lower left in the GLB view
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "Scene/Skyscraper/skyscraper.glb").is_file())
SCRIPTS = ROOT / "scripts/python"


def mirror_layout(replace):
    views = runpy.run_path(str(SCRIPTS / "open_skyscraper_views.py"))
    doc = views["triangle_descriptor"]()
    nodes = doc["nodes"]
    expected = ["Cross bracing", "Champagne glass", "Ribbon windows", "Limestone crown", "Plaza"]
    if (len(doc["meshes"]) != 5 or any(name not in doc["meshes"][i]["name"] for i, name in enumerate(expected))
            or any("children" in node for node in nodes) or doc.get("animations")):
        raise ValueError("Expected the original four static Mirror Court buildings and plaza")
    tower = {node["mesh"]: node for node in nodes if "mesh" in node}
    if "rotation" in tower[1] or "matrix" in tower[1]:
        raise ValueError("Expected an unrotated Champagne glass source instance")
    # Turn the original glass facade toward the plaza. Keep the source scale.
    target, turns = {"west": (0, 2), "south": (2, 1)}[replace]
    angle = turns * math.pi / 4  # Half-angle for the quaternion.
    copy = dict(tower[1], name=f"Champagne glass | {replace}", translation=tower[target]["translation"],
                rotation=[0, math.sin(angle), 0, math.cos(angle)])
    retained = [i for i in (0, 1, 2, 4) if i != target]
    towers = [copy if i == target else tower[i] for i in range(3)]
    doc["meshes"] = [doc["meshes"][i] for i in retained]
    doc["nodes"] = [dict(n, mesh=retained.index(n["mesh"])) for n in towers + [tower[4]]]
    doc["nodes"].extend(n for n in nodes if "mesh" not in n)
    doc["scenes"] = [dict(name="Mirror Court | three towers", nodes=list(range(len(doc["nodes"]))))]
    doc["scene"] = 0
    name = "mirrors-" + replace
    scene = views["write_triangles"](doc, name)

    assets = ROOT / "resource/comparison_bakes/Skyscraper/instanced-512-cubic"
    source = json.loads((assets / "instances.json").read_text())
    originals = {p["prototype"]: p["transform"] for p in source["instances"]}
    # Apply the same world Y rotation to the column-major voxel matrix.
    matrix = originals[1].copy()
    for _ in range(turns):
        for col in (0, 4, 8):
            matrix[col], matrix[col + 2] = matrix[col + 2], -matrix[col]
    matrix[12:15] = copy["translation"]
    manifest = views["WORK"] / f"{name}.json"
    layout = dict(
        prototypes=[dict(file=(assets / source["prototypes"][i]["file"]).as_posix()) for i in retained if i != 4],
        instances=[dict(prototype=retained.index(n["mesh"]), transform=matrix if i == target else originals[i])
                   for i, n in enumerate(towers)],
    )
    manifest.write_text(json.dumps(layout, indent=2))
    return scene, manifest


def open_mirrors(mogwai, renderer=RENDERER, bounces=BOUNCES, replace=REPLACE):
    if renderer not in ("ours", "pt") or bounces not in (0, 3):
        raise ValueError("Choose ours or pt and 0 or 3 bounces")
    scene, manifest = mirror_layout(replace)
    if renderer == "pt":
        pt = runpy.run_path(str(SCRIPTS / "open_skyscraper_pt.py"))
        graph = pt["open_skyscraper_pt"](mogwai, scene_path=scene)[bounces]
        mogwai.setActiveGraph(graph)
        return graph
    vox = runpy.run_path(str(SCRIPTS / "open_skyscraper_voxels.py"))
    return vox["open_skyscraper"](mogwai, bounces=bounces, manifest=manifest)


if "m" in globals():
    open_mirrors(m)
