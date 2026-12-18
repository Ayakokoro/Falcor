"""Extract shared canopies and breadfruit plus material-specific mountain palms."""
import hashlib
import math
from pathlib import Path
import re


GROUPS = {
    "isMountainA": {"xgFoliageC": 935, "xgCocoPalms": 107, "xgBreadFruit": 2},
    "isMountainB": {"xgFoliageB": 1625, "xgFoliageC": 740, "xgFoliageA": 6184,
                    "xgFoliageAd": 11287, "xgBreadFruit": 72, "xgCocoPalms": 515},
}
PLACEMENT = re.compile(
    r'AttributeBegin\s+ConcatTransform\s*\[([^\]]+)\]\s+ObjectInstance\s+"([^"]+)"\s+AttributeEnd'
)
CANOPY = "xgFoliageC_treeMadronaBaked_canopyOnly_lo"
BREADFRUIT = "xgBreadFruit_archiveBreadFruitBaked"


def _active(path):
    return re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8-sig"))


def _canopy_key(assets, geometry, materials):
    # Sharing is valid for the current diffuse fallback. MountainB uses a
    # transmission material with the same reflectance as MountainA's diffuse.
    mesh = re.fullmatch(
        r'AttributeBegin NamedMaterial "([^"]+)" Shape "plymesh" "string filename" "([^"]+)" AttributeEnd',
        " ".join(_active(assets / geometry).split()),
    )
    if mesh is None:
        raise ValueError(f"Unexpected canopy geometry in {geometry}")
    color = re.search(r'MakeNamedMaterial\s+"' + re.escape(mesh[1]) +
                      r'"(?:\s+"string type"\s*\[\s*"[^"]+"\s*\])?\s+"rgb reflectance"\s*\[([^\]]+)\]',
                      materials)
    if color is None:
        raise ValueError(f"Missing canopy reflectance for {mesh[1]}")
    with (assets / mesh[2]).open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest(), tuple(map(float, color[1].split()))


def plans(assets: Path):
    """Return one local PBRT source and its original world placements per tree type."""
    assets = Path(assets)
    prefix = 'WorldBegin\nInclude "materials.pbrt"\n'
    objects = {}
    for mountain, groups in GROUPS.items():
        folder = assets / mountain
        declarations, _, body = _active(folder / f"{mountain}.pbrt").partition("AttributeBegin")
        prefix += declarations.strip() + "\n"
        expected = [f'{mountain}/{g}/{mountain}_{g}.pbrt' for g in groups]
        if mountain == "isMountainB":
            expected.append(f"{mountain}/xgFern/{mountain}_xgFern.pbrt")
        placement = (f'Include "{mountain}/objects.pbrt" AttributeBegin '
                     f'Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ] ObjectInstance "{mountain}" ')
        placement += " ".join(f'Include "{p}"' for p in expected) + " AttributeEnd AttributeEnd"
        if " ".join(body.split()) != placement:
            raise ValueError(f"Unexpected parent transform or groups in {mountain}")
        library = _active(folder / "objects.pbrt")
        for obj, rel in re.findall(r'ObjectBegin\s+"([^"]+)"\s+Include\s+"([^"]+)"\s+ObjectEnd', library):
            if obj in objects or not (assets / rel).is_file():
                raise ValueError(f"Missing or duplicate object definition for {obj}")
            objects[obj] = rel

    materials = _active(assets / "materials.pbrt") + "\n" + prefix
    canopy_key = _canopy_key(assets, objects[CANOPY], materials)
    result = {}
    for mountain, groups in GROUPS.items():
        for group, count in groups.items():
            path = assets / mountain / group / f"{mountain}_{group}.pbrt"
            text = _active(path)
            records = PLACEMENT.findall(text)
            if len(records) != count or PLACEMENT.sub("", text).strip():
                raise ValueError(f"Unexpected tree placements in {path}")
            for obj in {name for _, name in records}:
                if not obj.startswith(group + "_") or obj not in objects:
                    raise ValueError(f"Unexpected object {obj} in {path}")
                if group.startswith("xgFoliage"):
                    if obj != CANOPY and _canopy_key(assets, objects[obj], materials) != canopy_key:
                        raise ValueError(f"Canopy geometry or reflectance differs for {obj}")
                elif group == "xgBreadFruit":
                    # Both mountains actually call A's unsuffixed archive.
                    if obj != BREADFRUIT:
                        raise ValueError(f"Unexpected breadfruit object {obj}")
                elif not re.fullmatch(r'xgCocoPalms_isPalmRig\d*(?:-B)?', obj):
                    raise ValueError(f"Unexpected palm object {obj}")
            for values, obj in records:
                transform = list(map(float, values.split()))
                if len(transform) != 16 or not all(map(math.isfinite, transform)) or transform[3::4] != [0, 0, 0, 1]:
                    raise ValueError(f"Invalid PBRT transform in {path}")
                if group.startswith("xgFoliage"):
                    key, obj = "mountain_canopy", CANOPY
                else:
                    key = "mountain_breadfruit" if obj == BREADFRUIT else obj
                if key not in result:
                    source = (prefix + f'ObjectBegin "{obj}"\nInclude "{objects[obj]}"\n'
                              f'ObjectEnd\nObjectInstance "{obj}"\n')
                    result[key] = dict(name=key, side=256 if group == "xgCocoPalms" else 128,
                                       source=source, placements=[])
                result[key]["placements"].append(dict(transform=transform, group=group, mountain=mountain))
    if len(result) != 29 or sum(len(p["placements"]) for p in result.values()) != 21467:
        raise ValueError("Unexpected mountain tree or prototype count")
    return result
