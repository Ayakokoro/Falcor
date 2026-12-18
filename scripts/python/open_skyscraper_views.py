"""Load an alternate Mirror Court framing in Mogwai without editing the source GLB."""
import json
import math
from pathlib import Path
import runpy
import struct

from falcor import float3


VIEW = "plaza"  # plaza, tighter, canopy
RENDERER = "ours"  # ours, pt
VIEWS = {
    "plaza": ((384, 95, 245), (0, 188, 0), (0, 1, 0), 48),
    "tighter": ((346, 44, 207), (0, 163, 0), (0, 1, 0), 46),
    "canopy": ((0, 1.64, 0), (10, 201, -8), (-0.742, 0, 0.67), 102),
}
COURT = [(-137, 0, 3), (120, 0, 0), (5, 0, -145), (1, 0, 145)]
SCENE = Path("Scene/Skyscraper/skyscraper.pyscene")
ROOT = next(p for p in Path(__file__).resolve().parents if (p / SCENE).is_file())
SCRIPTS = ROOT / "scripts/python"
WORK = ROOT / "build/skyscraper-512-cubic/views"


def court_manifest(assets):
    # Instance matrices in the manifest use column-major order.
    doc = json.loads((assets / "instances.json").read_text())
    for prototype in doc["prototypes"]:
        prototype["file"] = (assets / prototype["file"]).as_posix()
    for placement in doc["instances"]:
        placement["transform"][12:15] = COURT[placement["prototype"]]
    path = WORK / "canopy.json"
    path.write_text(json.dumps(doc, indent=2))
    return path


def triangle_descriptor():
    # Point a small glTF descriptor into the existing GLB binary chunk.
    # The vertex data and textures stay shared by the alternate layouts.
    scene = ROOT / SCENE
    source = scene.with_suffix(".glb")
    with source.open("rb") as stream:
        magic, version, length, size, kind = struct.unpack("<4sIII4s", stream.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError("Invalid Mirror Court GLB")
        doc = json.loads(stream.read(size))
        _, chunk = struct.unpack("<I4s", stream.read(8))
        offset = stream.tell()
    if chunk != b"BIN\0" or len(doc["buffers"]) != 1:
        raise ValueError("Expected a single embedded GLB buffer")
    doc["buffers"] = [dict(uri="../../../Scene/Skyscraper/skyscraper.glb", byteLength=length)]
    for view in doc["bufferViews"]:
        view["byteOffset"] = offset + view.get("byteOffset", 0)
    return doc


def write_triangles(doc, name):
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{name}.gltf").write_text(json.dumps(doc), encoding="utf8")
    path = WORK / f"{name}.pyscene"
    path.write_text((ROOT / SCENE).read_text().replace("skyscraper.glb", f"{name}.gltf")
                    .replace("../EnvMap/", "../../../Scene/EnvMap/"))
    return path


def court_triangles():
    doc = triangle_descriptor()
    for node in doc["nodes"]:
        if node.get("mesh") in range(4):
            node["translation"] = COURT[node["mesh"]]
    return write_triangles(doc, "canopy")


def set_view(camera, view):
    eye, target, up, fovy = VIEWS[view]
    camera.position = float3(*eye)
    camera.target = float3(*target)
    camera.up = float3(*up)
    camera.frameHeight = 24
    camera.focalLength = 12 / math.tan(math.radians(fovy) / 2)
    camera.aspectRatio = 15 / 14


def open_view(mogwai, view=VIEW, renderer=RENDERER):
    if view not in VIEWS or renderer not in ("ours", "pt"):
        raise ValueError("Choose plaza, tighter or canopy with ours or pt")
    if view == "canopy":
        WORK.mkdir(parents=True, exist_ok=True)
    if renderer == "pt":
        pt = runpy.run_path(str(SCRIPTS / "open_skyscraper_pt.py"))
        scene = court_triangles() if view == "canopy" else ROOT / SCENE
        graph = pt["open_skyscraper_pt"](mogwai, scene_path=scene)[3]
        mogwai.setActiveGraph(graph)
    else:
        vox = runpy.run_path(str(SCRIPTS / "open_skyscraper_voxels.py"))
        assets = vox["ASSETS"]
        manifest = court_manifest(assets) if view == "canopy" else assets / "instances.json"
        graph = vox["open_skyscraper"](mogwai, bounces=3, manifest=manifest)
    set_view(mogwai.scene.camera, view)
    return graph


if "m" in globals():
    open_view(m)
