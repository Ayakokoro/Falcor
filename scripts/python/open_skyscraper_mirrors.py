"""Mirror Court with two opposing glass facades and the ribbon-window tower."""
import json
import math
from pathlib import Path
import runpy


RENDERER = "ours"  # "ours" or "pt"
BOUNCES = 3        # 0 for direct lighting
LAYOUT = "reflections"  # "west" and "south" retain the original GLB view.
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "Scene/Skyscraper/skyscraper.glb").is_file())
SCRIPTS = ROOT / "scripts/python"


def placed_glass(source, position, yaw, label):
    angle = math.radians(yaw) / 2
    return dict(source, name=f"Champagne glass | {label}", translation=position,
                rotation=[0, math.sin(angle), 0, math.cos(angle)])


def voxel_matrix(node):
    # Mirror Court towers only rotate about Y. Use the same glTF transforms for both paths.
    qx, qy, qz, qw = node.get("rotation", (0, 0, 0, 1))
    if qx or qz or "matrix" in node:
        raise ValueError("Expected a tower with a Y-axis rotation")
    c, s = 1 - 2 * qy * qy, 2 * qw * qy
    x, y, z = node.get("scale", (1, 1, 1))
    return [c*x, 0, -s*x, 0, 0, y, 0, 0, s*z, 0, c*z, 0, *node["translation"], 1]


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
    if replace == "reflections":
        # A small angle between the mirrors keeps the high-frequency ribbon windows
        # near the edges of the reflections. Both towers share the same local grid.
        towers = [
            placed_glass(tower[1], [-49, 0, 3], 183, "west"),
            placed_glass(tower[1], [46, 0, 0], -3, "east"),
            dict(tower[2], translation=[5, 0, -92]),
        ]
    else:
        target, yaw = {"west": (0, 180), "south": (2, 90)}[replace]
        towers = [tower[i] for i in range(3)]
        towers[target] = placed_glass(tower[1], tower[target]["translation"], yaw, replace)
    retained = sorted({n["mesh"] for n in towers}) + [4]
    doc["meshes"] = [doc["meshes"][i] for i in retained]
    doc["nodes"] = [dict(n, mesh=retained.index(n["mesh"])) for n in towers + [tower[4]]]
    doc["nodes"].extend(n for n in nodes if "mesh" not in n)
    doc["scenes"] = [dict(name="Mirror Court | three towers", nodes=list(range(len(doc["nodes"]))))]
    doc["scene"] = 0
    name = "mirrors-" + replace
    scene = views["write_triangles"](doc, name)

    assets = ROOT / "resource/comparison_bakes/Skyscraper/instanced-512-cubic"
    source = json.loads((assets / "instances.json").read_text())
    grids = {i: assets / source["prototypes"][i]["file"] for i in retained if i != 4}
    if replace == "reflections":
        fine = assets.parent / "reflection-glass-1024/grids/mesh_001.bin"
        if all(Path(str(fine) + ext).is_file() for ext in ("", ".meta", ".vmat", ".vbm")):
            grids[1] = fine
        else:
            print("Using the 512 glass grid. Run python scripts/python/bake_skyscraper.py --reflection-glass for 1024.")
    manifest = views["WORK"] / f"{name}.json"
    layout = dict(
        prototypes=[dict(file=grid.as_posix()) for grid in grids.values()],
        instances=[dict(prototype=retained.index(n["mesh"]), transform=voxel_matrix(n)) for n in towers],
    )
    manifest.write_text(json.dumps(layout, indent=2))
    return scene, manifest


def open_mirrors(mogwai, renderer=RENDERER, bounces=BOUNCES, replace=LAYOUT):
    if renderer not in ("ours", "pt") or bounces not in (0, 3):
        raise ValueError("Choose ours or pt and 0 or 3 bounces")
    scene, manifest = mirror_layout(replace)
    size = 512 if replace == "reflections" else None
    if renderer == "pt":
        pt = runpy.run_path(str(SCRIPTS / "open_skyscraper_pt.py"))
        graph = pt["open_skyscraper_pt"](mogwai, scene_path=scene, square_size=size)[bounces]
        mogwai.setActiveGraph(graph)
    else:
        vox = runpy.run_path(str(SCRIPTS / "open_skyscraper_voxels.py"))
        graph = vox["open_skyscraper"](mogwai, bounces=bounces, manifest=manifest, square_size=size)
    if replace == "reflections":
        from falcor import float3
        camera = mogwai.scene.camera
        camera.position = float3(-1.5, 1.64, 4)
        camera.target = float3(-1.5, 101.64, 0)
        roll = math.radians(43)
        camera.up = float3(-math.sin(roll), 0.04 * math.cos(roll), math.cos(roll))
        camera.frameHeight = 24
        camera.focalLength = 12 / math.tan(math.radians(80) / 2)
        camera.aspectRatio = 1.0
        mogwai.scene.envMap.rotation = float3(0, 51, 0)
    return graph


if "m" in globals():
    open_mirrors(m)
