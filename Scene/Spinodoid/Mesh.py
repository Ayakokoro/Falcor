"""Export the same closed triangulation to millimetre STL and Falcor PLY."""

import gzip
import json
import struct

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, csgraph

from Design import SIDE, DIR, N, OUT, dependencies
from Screen import unpack

dependencies()
from skimage.measure import marching_cubes  # noqa: E402
import manifold3d as mf  # noqa: E402

STL = OUT / "Spinodoid-25.4mm.stl"
PLY = DIR / "Specimen.ply.gz"


def extract():
    # Anti-alias the binary voxel centers before taking the 50% contour.
    n = N // 2
    a = unpack().reshape(n, 2, n, 2, n, 2).mean(axis=(1, 3, 5), dtype=np.float32)
    field = ndi.gaussian_filter(a, 0.68, mode="nearest") - 0.5
    # Reflect the magnitude to put caps on the six true faces of the cut.
    # The ghost layer is in air. Avoid exactly-zero samples in the contourer.
    field[np.abs(field) < 1.0e-5] = 1.0e-5
    b = -np.abs(np.pad(field, 1, mode="edge"))
    b[1:-1, 1:-1, 1:-1] = field
    zyx, tri, _, _ = marching_cubes(b, 0.0, method="lewiner", allow_degenerate=False)
    vertices = np.ascontiguousarray((zyx[:, ::-1] - 0.5) * np.float32(SIDE / n))
    faces = tri.copy()
    print("contour", vertices.shape, faces.shape)
    graph = coo_matrix(
        (np.ones(faces.size, np.int8), (faces.ravel(), faces[:, [1, 2, 0]].ravel())),
        shape=(len(vertices),) * 2,
    ).tocsr()
    k, lab = csgraph.connected_components(graph, directed=False)
    if k > 1:
        mask = lab == np.argmax(np.bincount(lab))
        vertices = vertices[mask]
        faces = (np.cumsum(mask, dtype="i") - 1)[faces[mask[faces[:, 0]]]]
    if volume(vertices, faces) < 0:
        faces = faces[:, ::-1].copy()
    return vertices, faces, int(k)


def volume(v, t):
    return sum(np.linalg.det(v[tri].astype(float)).sum() for tri in np.array_split(t, 32)) / 6.0


def validate(v, t):
    # Check orientation, links and topology independently of the contourer.
    solid = mf.Manifold(mf.Mesh(np.ascontiguousarray(v, "f"), np.ascontiguousarray(t, np.uint32)))
    if solid.status() != mf.Error.NoError or solid.is_empty():
        raise RuntimeError(f"Manifold check failed: {solid.status()}")
    print("manifold", solid.status(), solid.num_tri(), solid.genus())
    edges = t.ravel().astype("int64") * len(v) + t[:, [1, 2, 0]].ravel()
    reverse = (edges % len(v)) * len(v) + (edges // len(v))
    edges.sort()
    reverse.sort()
    assert not (edges[1:] == edges[:-1]).any() and np.array_equal(edges, reverse)
    assert np.allclose(v.min(0), 0.0) and np.allclose(v.max(0), SIDE)
    vol = volume(v, t)
    assert vol > 0 and abs(vol - solid.volume()) < 1.0e-5 * vol
    return dict(
        vertices=len(v),
        triangles=len(t),
        genus=int(solid.genus()),
        volume_mm3=float(vol),
        fraction=float(vol / SIDE**3),
        area_mm2=solid.surface_area(),
        dimensions_mm=np.ptp(v, axis=0).tolist(),
        opposite_edges=True,
        manifold=str(solid.status()),
    )


BLOCK = np.dtype([("normal", "<3f4"), ("xyz", "<9f4"), ("attr", "<u2")])


def stl(v, t):
    with STL.open("wb") as f:
        f.write(b"Columnar double-band spinodoid. Coordinates in millimeters.".ljust(80))
        f.write(struct.pack("<I", len(t)))
        for faces in np.array_split(t, 24):
            rec = np.zeros(len(faces), BLOCK)
            a = v[faces]
            normal = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
            size = np.linalg.norm(normal, axis=1, keepdims=True)
            assert size.min() > 0.0
            rec["normal"] = normal / size
            rec["xyz"] = a.reshape(-1, 9)
            rec.tofile(f)
    with STL.open("rb") as f:
        f.seek(80)
        assert struct.unpack("<I", f.read(4))[0] == len(t)
        for faces in np.array_split(t, 24):
            rec = np.fromfile(f, dtype=BLOCK, count=len(faces))
            assert np.array_equal(rec["xyz"].reshape(-1, 3, 3), v[faces])
        assert not f.read(1)


def ply(v, t):
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(t)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    a = np.empty(len(t), dtype=[("count", "u1"), ("idx", "<3i4")])
    a["count"] = 3
    a["idx"] = t
    with gzip.GzipFile(PLY, "wb", compresslevel=4, mtime=0) as dest:
        dest.write(header.encode("ascii"))
        dest.write((v / SIDE - 0.5).astype("<f4").tobytes())
        dest.write(a.tobytes())


def main():
    vertices, faces, parts = extract()
    stats = validate(vertices, faces)
    stats["extracted_components"] = parts
    stl(vertices, faces)
    ply(vertices, faces)
    np.savez(OUT / "triangles.npz", xyz=vertices, indices=faces)
    print(stats)
    (OUT / "mesh.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
