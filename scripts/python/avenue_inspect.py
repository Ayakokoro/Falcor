"""Inspect the Glass Avenue GLB and export only the street surfaces and cameras.

From the repository root run: python -B scripts/python/avenue_inspect.py
Reads the JSON and the selected buffer views only. All ids in the reports refer
to the input GLB. Mesh ids in ground.glb are remapped to the range [0, 3].
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import struct
from uuid import uuid4

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
GROUND = {90: "Asphalt streets", 91: "Sidewalks and curbs",
          92: "White road markings", 93: "Yellow center lines"}


def read_header(path):
    with path.open("rb") as f:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON"):
            raise ValueError(f"Not a glTF 2.0 binary: {path}")
        header = f.read(length)
        doc = json.loads(header)
        binary, kind = struct.unpack("<I4s", f.read(8))
        offset = f.tell()
    if (kind != b"BIN\0" or size != offset + binary or len(doc["buffers"]) != 1 or
            "uri" in doc["buffers"][0] or not 0 <= binary - doc["buffers"][0]["byteLength"] <= 3):
        raise ValueError("Expected a single embedded BIN chunk")
    return doc, offset, hashlib.sha256(header).hexdigest()


def analyze(doc):
    # Glass Avenue is a flat scene. Reject unexpected edits rather than
    # accidentally dropping an ancestor transform or an extra ground mesh.
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    nodes = doc["nodes"]
    meshes = doc["meshes"]
    if (len(meshes) != 94 or any(meshes[i]["name"] != name for i, name in GROUND.items())
            or sorted(roots) != list(range(len(nodes))) or doc.get("animations")):
        raise ValueError("Expected the flat 94-mesh Glass Avenue scene with four street meshes")
    groups = [[] for _ in meshes]
    for i, node in enumerate(nodes):
        if any(k in node for k in ("children", "skin", "matrix", "weights")):
            raise ValueError(f"Expected static root nodes in TRS format, got node {i}")
        if "mesh" in node:
            groups[node["mesh"]].append(i)

    rows = []
    for index, (mesh, ids) in enumerate(zip(meshes, groups)):
        primitives = mesh["primitives"]
        if not ids or any(p.get("mode", 4) != 4 or "targets" in p for p in primitives):
            raise ValueError(f"Unsupported or unplaced triangle mesh {index}")
        pos = [doc["accessors"][p["attributes"]["POSITION"]] for p in primitives]
        counts = [doc["accessors"][p.get("indices", p["attributes"]["POSITION"])]["count"]
                  for p in primitives]
        if any(c % 3 for c in counts):
            raise ValueError(f"Invalid triangle count in {index}")
        lo = np.min([p["min"] for p in pos], axis=0)
        hi = np.max([p["max"] for p in pos], axis=0)
        scales, boxes = [], []
        for node_id in ids:
            n = nodes[node_id]
            scale = np.array(n.get("scale", [1, 1, 1]))
            scales.append(scale)
            quat = np.array(n.get("rotation", [0, 0, 0, 1]))
            x, y, z, w = quat / np.linalg.norm(quat)
            rotation = np.array([
                [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
            ])
            linear = rotation @ np.diag(scale)
            center = linear @ ((hi + lo) / 2) + n.get("translation", [0, 0, 0])
            delta = np.abs(linear) @ ((hi - lo) / 2)
            boxes.append([center - delta, center + delta])
        bounds = np.array(boxes)
        scales = np.array(scales)
        rows.append(dict(
            mesh_index=index, name=mesh["name"], role="ground" if index in GROUND else "building",
            instances=len(ids), primitives=len(primitives), triangles=sum(counts)//3,
            placed_triangles=sum(counts)//3*len(ids), material_indices=sorted({p["material"] for p in primitives}),
            local_min=lo.tolist(), local_max=hi.tolist(), local_extent=(hi-lo).tolist(),
            world_scale_min=scales.min(axis=0).tolist(), world_scale_max=scales.max(axis=0).tolist(),
            world_min=bounds[:, 0].min(axis=0).tolist(), world_max=bounds[:, 1].max(axis=0).tolist(),
            max_placed_extent=float((bounds[:, 1]-bounds[:, 0]).max()), node_indices=ids,
        ))
    return rows


def totals(rows):
    result = {k: sum(r[k] for r in rows)
              for k in ("instances", "primitives", "triangles", "placed_triangles")}
    result.update(meshes=len(rows), repeated_meshes=sum(r["instances"] > 1 for r in rows),
                  world_min=np.min([r["world_min"] for r in rows], axis=0).tolist(),
                  world_max=np.max([r["world_max"] for r in rows], axis=0).tolist())
    return result


def ground_document(doc, *, ground_meshes=GROUND, scene_name="Avenue streets"):
    """Compact the selected meshes' accessor and texture dependencies on copies."""
    ids = list(ground_meshes)
    nodes = [copy.deepcopy(n) for n in doc["nodes"] if n.get("mesh") in ids or "camera" in n]
    for n in nodes:
        if "mesh" in n:
            n["mesh"] = ids.index(n["mesh"])
    meshes = [copy.deepcopy(doc["meshes"][i]) for i in ids]
    out = dict(asset=doc["asset"], scene=0, scenes=[dict(name=scene_name, nodes=list(range(len(nodes))))],
               nodes=nodes, meshes=meshes, cameras=doc["cameras"])
    remap = {}

    def reference(table, obj, key):
        old = obj[key]
        if (table, old) not in remap:
            records = out.setdefault(table, [])
            remap[table, old] = len(records)
            records.append(copy.deepcopy(doc[table][old]))
        obj[key] = remap[table, old]

    for mesh in meshes:
        for p in mesh["primitives"]:
            for attr in p["attributes"]:
                reference("accessors", p["attributes"], attr)
            reference("accessors", p, "indices")
            reference("materials", p, "material")
    for material in out["materials"]:
        for values in (material, material["pbrMetallicRoughness"]):
            for key, value in values.items():
                if key.endswith("Texture"):
                    reference("textures", value, "index")
    for texture in out["textures"]:
        reference("images", texture, "source")
        reference("samplers", texture, "sampler")
    for obj in out["accessors"] + out["images"]:
        reference("bufferViews", obj, "bufferView")
    segments = []
    length = 0
    for view in out["bufferViews"]:
        src, size = view.get("byteOffset", 0), view["byteLength"]
        if view["buffer"] or src < 0 or src + size > doc["buffers"][0]["byteLength"]:
            raise ValueError("Invalid source buffer view")
        segments.append((src, size))
        view["byteOffset"] = length
        length += size + (-size % 4)
    out["buffers"] = [{"byteLength": length}]
    return out, segments


def ground_texture_transforms(doc):
    """Fold shared glTF texture transforms into UV0 for Falcor's Assimp importer."""
    transforms = {}
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            material = doc["materials"][p["material"]]
            maps = [v for d in (material, material["pbrMetallicRoughness"])
                    for k, v in d.items() if k.endswith("Texture")]
            if not maps:
                continue
            changes = [m.get("extensions", {}).pop("KHR_texture_transform", {}) for m in maps]
            transform = changes[0]
            if any(c != transform for c in changes) or transform.keys() - {"scale", "offset"}:
                raise ValueError(f"Expected a shared scale and offset for {mesh['name']}")
            if not transform:
                continue
            for m in maps:
                if not m.get("extensions"):
                    m.pop("extensions", None)
            uv = doc["accessors"][p["attributes"]["TEXCOORD_0"]]
            idx = uv["bufferView"]
            view = doc["bufferViews"][idx]
            if (uv["componentType"] != 5126 or uv["type"] != "VEC2" or uv.get("byteOffset", 0)
                    or view["byteLength"] != 8 * uv["count"] or idx in transforms):
                raise ValueError("Expected one packed float2 UV buffer per ground mesh")
            transforms[idx] = transform
    return transforms


def export_ground(source, offset, doc, segments, dest):
    transforms = ground_texture_transforms(doc)

    def read_view(f, index):
        src, size = segments[index]
        f.seek(offset + src)
        data = f.read(size)
        if len(data) != size:
            raise EOFError("Short read in ground GLB")
        if index in transforms:
            transform = transforms[index]
            uv = np.frombuffer(data, dtype="<f4").reshape(-1, 2)
            scale = np.asarray(transform.get("scale", [1, 1]), dtype="<f4")
            shift = np.asarray(transform.get("offset", [0, 0]), dtype="<f4")
            return (uv * scale + shift).tobytes()
        return data

    payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    length = doc["buffers"][0]["byteLength"]
    with source.open("rb") as f, dest.open("wb") as out:
        out.write(struct.pack("<4sIII4s", b"glTF", 2, 28+len(payload)+length, len(payload), b"JSON"))
        out.write(payload)
        out.write(struct.pack("<I4s", length, b"BIN\0"))
        for i, (_, size) in enumerate(segments):
            out.write(read_view(f, i))
            out.write(bytes(-size % 4))
    actual, start, _ = read_header(dest)
    if actual != doc:
        raise ValueError("GLB header round trip failed")
    with source.open("rb") as f, dest.open("rb") as g:
        for i, view in enumerate(actual["bufferViews"]):
            g.seek(start + view["byteOffset"])
            if read_view(f, i) != g.read(view["byteLength"]):
                raise ValueError("Ground buffer view differs from source")


def inspect(source, output):
    doc, offset, json_digest = read_header(source)
    rows = analyze(doc)
    ground, segments = ground_document(doc)
    summary = dict(source=source.name, source_bytes=source.stat().st_size, source_json_sha256=json_digest,
                   scene=doc["scenes"][doc.get("scene", 0)]["name"], nodes=len(doc["nodes"]),
                   cameras=len(doc["cameras"]), materials=len(doc["materials"]), textures=len(doc["textures"]),
                   lights=len(doc["extensions"]["KHR_lights_punctual"]["lights"]),
                   bounds_method="Union of transformed mesh-local POSITION accessor AABBs",
                   all=totals(rows), building=totals([r for r in rows if r["role"] == "building"]),
                   ground=totals([r for r in rows if r["role"] == "ground"]),
                   ground_source_mesh_ids=list(GROUND), meshes=rows)
    output.mkdir(parents=True, exist_ok=True)
    if source == (output / "ground.glb").resolve():
        raise ValueError("Output must be separate from the original GLB")
    names = ("ground.glb", "scene-meshes.csv", "scene-summary.json")
    staged = {name: output / f".{name}.{uuid4().hex}.tmp" for name in names}
    try:
        export_ground(source, offset, ground, segments, staged["ground.glb"])
        with staged["scene-meshes.csv"].open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with staged["scene-summary.json"].open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        for name, path in staged.items():
            path.replace(output/name)
    finally:
        for path in staged.values():
            path.unlink(missing_ok=True)
    print(output)
    for group in ("building", "ground"):
        print(group, summary[group])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=ROOT/"Scene/Avenue/Avenue.glb")
    cli.add_argument("--output", type=Path, default=ROOT/"resource/comparison_bakes/Avenue/objects-max256-to32")
    args = cli.parse_args()
    inspect(args.source.resolve(), args.output.resolve())
