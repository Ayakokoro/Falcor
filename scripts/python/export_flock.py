"""Blender background exporter for the static Flock-100M scene.

Run blender --background --factory-startup --disable-autoexec Flock-100M.blend
    --python-exit-code 1 --python scripts/python/export_flock.py
"""
from collections import defaultdict
from pathlib import Path
import json
import math
import shutil
import struct
import tempfile

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "Scene/Flock/Flock-100M.glb"
ASSETS = ROOT / "resource/comparison_bakes/Flock-100M"
SCENE = bpy.context.scene
# Blender Z-up to glTF Y-up.
R = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.all(n > 0):
        raise ValueError("Zero length strand axis or surface normal")
    return v / n


def attr(data, key, count, dtype="f"):
    a = np.empty(count, dtype=dtype)
    data.foreach_get(key, a.ravel())
    return a


def tubes(curves):
    # Use a transported frame for each strand. A triangular cross-section
    # keeps fine down affordable. Thicker stems get a rounder section.
    n = len(curves.points)
    xyz = attr(curves.attributes["position"].data, "vector", (n, 3))
    radii = attr(curves.attributes["radius"].data, "value", n)
    offsets = attr(curves.curve_offset_data, "value", len(curves.curves)+1, "i")
    sizes = np.diff(offsets)
    if sizes.min() < 2 or sizes.min() != sizes.max() or np.min(radii) <= 0:
        raise ValueError(f"Unexpected strand layout in {curves.name}")
    length = int(sizes[0])
    xyz = xyz.reshape(-1, length, 3)
    axis = unit(np.diff(xyz, axis=1))
    tangent = np.concatenate((axis[:, :1], unit(axis[:, :-1]+axis[:, 1:]), axis[:, -1:]), axis=1)
    first = tangent[:, 0]
    ref = np.eye(3, dtype="f")[np.argmin(np.abs(first), axis=1)]
    frame = np.empty_like(tangent)
    frame[:, 0] = unit(np.cross(first, ref))
    for j in range(1, length):
        a, b = tangent[:, j-1], tangent[:, j]
        h = unit(a+b)
        v = frame[:, j-1]
        frame[:, j] = unit(v - 2*h*np.sum(v*h, axis=1, keepdims=True))
    sides = 8 if n < 1000 else 3
    theta = np.arange(sides, dtype="f") * (2*math.pi/sides)
    normal = (frame[:, :, None]*np.cos(theta)[:, None]
              + np.cross(tangent, frame)[:, :, None]*np.sin(theta)[:, None])
    pos = xyz[:, :, None]+normal*radii.reshape(-1, length, 1, 1)
    i = np.arange(n*sides, dtype=np.uint32).reshape(-1, length, sides)[:, :-1]
    j = np.roll(i, -1, axis=-1)
    tri = np.stack((i, j, i+sides, j, j+sides, i+sides), axis=-1)
    yield 0, pos.reshape(-1, 3), normal.reshape(-1, 3), tri.reshape(-1, 3)


def mesh_parts(mesh):
    # Flock's meshes have constant materials and no UV maps. Preserve flat
    # faces and corner normals, including split normals at sharp edges.
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    verts = attr(mesh.vertices, "co", (len(mesh.vertices), 3))
    loops = attr(mesh.loop_triangles, "loops", (count, 3), "i")
    ids = attr(mesh.loops, "vertex_index", len(mesh.loops), "i")
    normal = attr(mesh.corner_normals, "vector", (len(mesh.loops), 3))
    slots = attr(mesh.loop_triangles, "material_index", count, "i")
    for idx in np.unique(slots):
        corners, tris = np.unique(loops[slots == idx].ravel(), return_inverse=True)
        yield idx, verts[ids[corners]], unit(normal[corners]), tris.reshape(-1, 3)


def material(m):
    shader, = [n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]
    def get(name):
        x = shader.inputs[name]
        if x.is_linked:
            raise ValueError(f"Cannot represent linked input {m.name} / {name}")
        return x.default_value
    pbr = dict(baseColorFactor=list(get("Base Color")), metallicFactor=get("Metallic"),
               roughnessFactor=get("Roughness"))
    data = dict(name=m.name, pbrMetallicRoughness=pbr, doubleSided=True)
    strength = get("Emission Strength")
    if strength:
        data["emissiveFactor"] = [v*min(1, strength) for v in get("Emission Color")[:3]]
        if strength > 1:
            data.setdefault("extensions", {})["KHR_materials_emissive_strength"] = dict(emissiveStrength=strength)
    transmission = get("Transmission Weight")
    if transmission:
        data.setdefault("extensions", {})["KHR_materials_transmission"] = dict(transmissionFactor=transmission)
        data["extensions"]["KHR_materials_ior"] = dict(ior=get("IOR"))
    return data


def environment(world):
    # Resample the packed Blender equirectangular texture into Falcor's
    # lat-long convention. Blender image pixels run from bottom to top.
    from mathutils import Euler
    nodes = {n.type: n for n in world.node_tree.nodes}
    env = nodes["TEX_ENVIRONMENT"].image
    mapping = nodes["MAPPING"]
    rot = Euler(tuple(mapping.inputs["Rotation"].default_value), "XYZ").to_matrix()
    matrix = np.array(rot)
    if mapping.vector_type == "TEXTURE":
        matrix = matrix.T
    strength = nodes["BACKGROUND"].inputs["Strength"].default_value
    w, h = env.size
    data = np.empty((h, w, 4), dtype="f")
    env.pixels.foreach_get(data.ravel())
    pixels = np.empty_like(data)
    phi = (2*(np.arange(w)+0.5)/w-1)*np.pi
    for row in range(h):
        theta = (1-(row+.5)/h)*np.pi
        v = np.stack((np.sin(theta)*np.sin(phi), np.sin(theta)*np.cos(phi),
                      np.full(w, np.cos(theta))))
        x, y, z = matrix @ v
        u = (0.5-np.arctan2(y, x)/(2*np.pi))*w-.5
        t = np.clip((.5+np.arcsin(z.clip(-1, 1))/np.pi)*h-.5, 0, h-1)
        ix, iy = np.floor(u).astype(int), np.floor(t).astype(int)
        fx, fy = (u-ix)[:, None], (t-iy)[:, None]
        def sample(j):
            return (1-fx)*data[j, ix % w]+fx*data[j, (ix+1) % w]
        pixels[row] = (1-fy)*sample(iy)+fy*sample(np.minimum(h-1, iy+1))
    pixels[:, :, :3] *= strength
    dst = bpy.data.images.new("Flock environment", width=w, height=h, float_buffer=True)
    dst.pixels.foreach_set(pixels.ravel())
    dst.file_format = "OPEN_EXR"
    dst.filepath_raw = str(ASSETS/"forest.exr")
    dst.save()
    print("Environment", env.name, env.size[:], mapping.vector_type, strength, flush=True)

def export():
    ASSETS.mkdir(parents=True, exist_ok=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    environment(SCENE.world)
    # Combine only objects that have exactly the same transforms at every
    # occurrence. Expressions remain independent from head and body.
    graph = bpy.context.evaluated_depsgraph_get()
    occurrences = defaultdict(list)
    sources = {}
    for instance in graph.object_instances:
        obj = instance.object
        if obj.type not in {"MESH", "CURVES"}:
            continue
        mats = tuple(m.material.name for m in obj.material_slots)
        key = (obj.type, obj.data.name, mats)
        sources[key] = obj.data
        occurrences[key].append(np.array(instance.matrix_world))
    groups = defaultdict(list)
    for key, matrices in occurrences.items():
        _, name, _ = key
        part = "shared"
        if len(matrices) == 1 and np.array_equal(matrices[0], np.eye(4)):
            if name == "Hill":
                part = "Hill"
            elif name.startswith("Velvet moss"):
                part = "Meadow moss"
            elif name == "Distant glints":
                part = name
            elif name.startswith(("Peduncle", "Stem", "Velvet on fern", "Fiddlehead")):
                part = "Flower stems and ferns"
            else:
                part = "Clover and dew"
        groups[part, np.asarray(matrices).tobytes()].append(key)
    mats = [material(m) for m in bpy.data.materials]
    lookup = {m["name"]: i for i, m in enumerate(mats)}
    ids = []
    doc = dict(asset=dict(version="2.0", generator="Flock-100M static strand export"),
               scene=0, scenes=[dict(nodes=ids)], nodes=[], meshes=[], materials=mats,
               accessors=[], bufferViews=[], cameras=[])
    extensions = set(k for m in mats for k in m.get("extensions", {}))
    def node(name, transform, **values):
        ids.append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=name, matrix=transform.flatten(order="F").tolist(), **values))

    cam = SCENE.camera
    fov = 2*math.atan(.5*cam.data.sensor_width*SCENE.render.resolution_y/SCENE.render.resolution_x/cam.data.lens)
    doc["cameras"].append(dict(type="perspective", name=cam.name, perspective=dict(
        yfov=fov, aspectRatio=SCENE.render.resolution_x/SCENE.render.resolution_y,
        znear=cam.data.clip_start, zfar=cam.data.clip_end)))
    node(cam.name, R @ np.array(cam.matrix_world), camera=0)
    lights = []
    for lamp in (obj for obj in SCENE.objects if obj.type == "LIGHT"):
        data = lamp.data
        if data.type == "SUN":
            extensions.add("KHR_lights_punctual")
            doc["extensions"] = {"KHR_lights_punctual": dict(lights=[dict(
                name=lamp.name, type="directional", intensity=data.energy*683, color=list(data.color))])}
            node(lamp.name, R @ np.array(lamp.matrix_world), extensions={"KHR_lights_punctual": dict(light=0)})
        else:
            lights.append(dict(name=lamp.name, size=data.size, shape=data.shape,
                               energy=data.energy, color=list(data.color),
                               matrix=(R @ np.array(lamp.matrix_world)).flatten(order="F").tolist()))
    doc["extensionsUsed"] = sorted(extensions)
    stats = dict(areaLights=lights, curveCount=0, placedCurves=0, triangles=0, placedTriangles=0)
    doc["extras"] = stats
    with tempfile.TemporaryFile(dir=OUTPUT.parent) as binary:
        def accessor(data, index=False, position=False):
            a = np.ascontiguousarray(data, dtype="<u4" if index else "<f4")
            if not index and not np.isfinite(a).all():
                raise ValueError("Non-finite vertex data")
            view = dict(buffer=0, byteOffset=binary.tell(), byteLength=a.nbytes, target=34963 if index else 34962)
            acc = dict(bufferView=len(doc["bufferViews"]), componentType=5125 if index else 5126,
                       count=a.size if index else len(a), type="SCALAR" if index else "VEC3")
            if position:
                acc.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
            doc["bufferViews"].append(view)
            doc["accessors"].append(acc)
            binary.write(a)
            return len(doc["accessors"])-1

        for (part, _), members in groups.items():
            kind, name, _ = members[0]
            label = part if part != "shared" else name
            mesh_id = len(doc["meshes"])
            mats = occurrences[members[0]]
            prims = []
            total = 0
            curves = 0
            for key in members:
                src = sources[key]
                if key[0] == "CURVES":
                    assert len(key[2]) == 1
                    curves += len(src.curves)
                    parts = tubes(src)
                else:
                    parts = mesh_parts(src)
                for slot, pos, normal, tri in parts:
                    assert tri.max() < len(pos) and len(pos) == len(normal)
                    attrs = dict(POSITION=accessor(pos, position=True), NORMAL=accessor(normal))
                    prims.append(dict(attributes=attrs, material=lookup[key[2][slot]], indices=accessor(tri, index=True)))
                    total += len(tri)
            doc["meshes"].append(dict(name=label, primitives=prims,
                extras=dict(triangles=total, strands=curves, sources=[k[1] for k in members])))
            for j, transform in enumerate(mats):
                node(f"{label} {j:03d}", R @ transform, mesh=mesh_id)
            stats["curveCount"] += curves
            stats["placedCurves"] += curves*len(mats)
            stats["triangles"] += total
            stats["placedTriangles"] += total*len(mats)
            print(mesh_id, label, len(mats), total, curves, flush=True)
        assert stats["placedCurves"] == 107672244 and stats["curveCount"] == 2560337
        size = binary.tell()
        doc["buffers"] = [dict(byteLength=size)]
        data = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8")
        data += b" " * (-len(data) % 4)
        binary.seek(0)
        tmp = OUTPUT.with_suffix(".glb.part")
        with tmp.open("wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, 28+len(data)+size, len(data), b"JSON"))
            f.write(data)
            f.write(struct.pack("<I4s", size, b"BIN\0"))
            shutil.copyfileobj(binary, f, 8*1024*1024)
        tmp.replace(OUTPUT)
    print(OUTPUT, OUTPUT.stat().st_size, stats["triangles"], stats["placedTriangles"], flush=True)


if __name__ == "__main__":
    export()
