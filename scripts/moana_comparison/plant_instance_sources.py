"""Extract local-space plants and PBRT world placements from Moana's plant groups."""
import math
from pathlib import Path
import re


COUNTS = {
    "isHibiscus": 5,
    "isHibiscusYoung": 6,
    "isPandanusA": 8,
    "isGardeniaA": 14,
    "isBayCedarA1": 9,
    "isIronwoodA1": 2,
    "isKava": 3,
}
PLACEMENT = re.compile(
    r'AttributeBegin\s+Transform\s*\[([^\]]+)\]\s+ObjectInstance\s+"([^"]+)"'
    r'((?:\s+Include\s+"[^"]+")+)\s+AttributeEnd'
)


def _active(path):
    return re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8-sig"))


def _plant(assets, name, count):
    library = f"{name}/objects.pbrt"
    entry = _active(assets / name / f"{name}.pbrt")
    # Reject unhandled transforms, extra geometry or lights surrounding the groups.
    outer = " ".join(PLACEMENT.sub("", entry).split())
    if outer != f'AttributeBegin Include "{library}" AttributeEnd':
        raise ValueError(f"Unexpected PBRT wrapper for {name}")
    definitions = re.findall(r'ObjectBegin\s+"([^"]+)"', _active(assets / library))
    if name not in definitions or len(set(definitions)) != len(definitions):
        raise ValueError(f"Missing or duplicate PBRT object in {library}")
    placements = []
    groups = None
    for values, obj, included in PLACEMENT.findall(entry):
        matrix = list(map(float, values.split()))
        if len(matrix) != 16 or not all(map(math.isfinite, matrix)) or matrix[3::4] != [0, 0, 0, 1]:
            raise ValueError(f"Invalid PBRT affine placement for {name}")
        # Keep PBRT's column-major layout, including each plant's original scale.
        placements.append(dict(transform=matrix))
        parts = re.findall(r'Include\s+"([^"]+)"', included)
        if groups is None:
            groups = parts
        if obj != name or parts != groups:
            raise ValueError(f"Plants in {name} do not share the same geometry")
    if len(placements) != count or len({tuple(p["transform"]) for p in placements}) != count:
        raise ValueError(f"Expected {count} distinct placements for {name}")

    # Keep every child transform local to the shared trunk, including the ten
    # Pandanus curve groups. Loading each plant's own library also preserves
    # the distinct "-young" bindings for the juvenile Hibiscus flowers/leaves.
    if len(set(groups)) != (10 if name == "isPandanusA" else 1) or len(set(groups)) != len(groups):
        raise ValueError(f"Missing or duplicate XGen groups for {name}")
    source = ['WorldBegin', 'Include "materials.pbrt"', 'AttributeBegin',
              f'Include "{library}"', f'ObjectInstance "{name}"']
    for path in groups:
        if not path.startswith(f"{name}/xg") or not (assets / path).is_file():
            raise ValueError(f"Missing or unexpected XGen group {path}")
        source.append(f'Include "{path}"')
    source.append('AttributeEnd')
    return dict(name=name, source="\n".join(source) + "\n", placements=placements)


def plans(assets: Path):
    """Produce one independent PBRT input per species for --pbrt-root assets."""
    return {name: _plant(assets, name, count) for name, count in COUNTS.items()}
