"""Export only the two dirt layers and topsoil of isDunesA for the coast pass."""
from pathlib import Path
import re

if __package__:
    from .merge_dunes_terrain import FACE, HEADER, VERTEX, read_surface
else:
    from merge_dunes_terrain import FACE, HEADER, VERTEX, read_surface


SURFACES = tuple(f"isDunesA_geometry_{i:05d}.ply" for i in (1, 2, 731))
FACE_COUNTS = (4492, 1224, 9274)
# The project's PBRT comparison loader uses linear gray and zero displacement
# for these Ptex materials. All three surfaces can share a coast material.
ALBEDO = (0.5, 0.5, 0.5)


def _active(path):
    text = path.read_text(encoding="utf-8-sig")
    return " ".join(re.sub(r"#[^\n]*", "", text).split())


def _check_source(folder):
    scene = _active(folder / "isDunesA.pbrt")
    placement = 'Transform [ 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 ] ObjectInstance "isDunesA"'
    definition = 'ObjectBegin "isDunesA" Include "isDunesA/isDunesA_geometry.pbrt" ObjectEnd'
    if placement not in scene or scene.count('ObjectInstance "isDunesA"') != 1:
        raise ValueError("Expected a single identity placement of isDunesA")
    if definition not in _active(folder / "objects.pbrt"):
        raise ValueError("Unexpected isDunesA object definition")

    # Select by the active Ptex binding. The hundreds of roots and shoots in
    # the same geometry file must stay in the voxel bake.
    geometry = _active(folder / "isDunesA_geometry.pbrt")
    pattern = (
        r'AttributeBegin Texture "([^"]+)" "spectrum" "ptex" "string filename" '
        r'\[ "\.\./textures/isDunesA/Color/(dirt000[12]|topsoil0001)_geo\.ptx" \] '
        r'(?:Texture "soil_Disp" "float" "ptex" "string filename" '
        r'\[ "\.\./textures/isDunesA/Displacement/topsoil0001_geo\.ptx" \] )?'
        r'Material "diffuse" "texture reflectance" "\1" (?:"texture displacement" "soil_Disp" )?'
        r'Shape "plymesh" "string filename" "isDunesA/([^"]+)" AttributeEnd'
    )
    found = [(m[2], m[3]) for m in re.finditer(pattern, geometry)]
    if found != list(zip(("dirt0001", "dirt0002", "topsoil0001"), SURFACES)):
        raise ValueError("Unexpected isDunesA dirt or topsoil surfaces")


def build_terrain(assets, out):
    """Merge the world-space terrain and return a list of Falcor coast entries."""
    folder = Path(assets) / "isDunesA"
    _check_source(folder)
    vertices, faces = bytearray(), bytearray()
    for name, expected in zip(SURFACES, FACE_COUNTS):
        n, points, triangles = read_surface(folder / name)
        if len(triangles) != expected * FACE.size:
            raise ValueError(f"Unexpected face count in {name}")
        base = len(vertices) // VERTEX.size
        vertices.extend(points)
        for size, i, j, k, face_id in FACE.iter_unpack(triangles):
            if size != 3 or min(i, j, k) < 0 or max(i, j, k) >= n:
                raise ValueError(f"Invalid triangle in {name}")
            faces.extend(FACE.pack(3, base + i, base + j, base + k, face_id))

    data = HEADER % (len(vertices) // VERTEX.size, len(faces) // FACE.size) + vertices + faces
    output = Path(out).resolve() / "dunes-a-terrain.ply"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        with output.open("xb") as f:
            f.write(data)
    if output.read_bytes() != data:
        raise ValueError(f"Refusing to overwrite different terrain geometry at {output}")
    return [dict(file=output.as_posix(), albedo=list(ALBEDO))]
