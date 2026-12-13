"""Check PBRT geometry, asset paths, and the prototype manifest."""
import json
from pathlib import Path
import struct
import subprocess
import sys

from test_visibility_pipeline import extension, scratch_directory


def check_curve_bakes(executable, root):
    source = root / "curve-source.pbrt"
    source.write_text(
        'WorldBegin\n'
        'Shape "curve" "string type" "flat" "integer degree" 2 '
        '"point3 P" [1 1 1 2 1 1 3 1 1] "float width" .5\n',
        encoding="ascii",
    )
    explicit = root / "curve-reference-mesh.pbrt"
    explicit.write_text(
        'WorldBegin\n'
        'Shape "trianglemesh" "point3 P" '
        '[1 1.25 1 1 .75 1 1 1 1.25 1 1 .75 3 1.25 1 3 .75 1 3 1 1.25 3 1 .75] '
        '"normal N" [0 0 1 0 0 1 0 -1 0 0 -1 0 0 0 1 0 0 1 0 -1 0 0 -1 0] '
        '"point2 uv" [0 0 0 1 0 0 0 1 1 0 1 1 1 0 1 1] '
        '"integer indices" [0 1 4 1 5 4 2 3 6 3 7 6]\n',
        encoding="ascii",
    )
    options = ["--grid-layout", "0", "0", "0", "1", "4", "4", "4", "--lod-levels", "1",
               "--clip-tile-size", "2", "-s", "8", "-t", "2", "--clean"]
    for entry, output in ((source, "curve.bin"), (explicit, "curve-reference.bin")):
        result = subprocess.run([str(executable), str(entry), *options, "--tmp-dir", str(root / "curve-tmp"),
                                 "-o", str(root / output)], capture_output=True, text=True, errors="replace")
        assert result.returncode == 0, result.stdout + result.stderr
    for suffix in (".bin", ".bin.vmat", ".bin.vbm"):
        assert (root / ("curve" + suffix)).read_bytes() == (root / ("curve-reference" + suffix)).read_bytes()

    source.write_text(
        'WorldBegin\nObjectBegin "mixed"\n'
        'Shape "trianglemesh" "point3 P" [1 1 1 2 1 1 1 2 1]\n'
        'Shape "curve" "string type" "cylinder" "string basis" "bspline" '
        '"point3 P" [2 2 0 2 2 1 2 2 2 2 2 3] "float width0" .5 "float width1" .25\n'
        'Shape "curve" "string type" "ribbon" "integer degree" 2 '
        '"point3 P" [1 2 1 2 2 1 3 2 1] "normal3 N" [0 0 1 0 0 1] '
        '"float width0" .5 "float width1" 0\n'
        'Shape "curve" "point3 P" [0 0 0 0 0 0 0 0 0 0 0 0]\n'
        'ObjectEnd\nObjectInstance "mixed"\n'
        'Translate 0 1 0\nObjectInstance "mixed"\n', encoding="ascii"
    )
    manifest = root / "curve-mixed.json"
    result = subprocess.run([str(executable), str(source), "--pbrt-instanced", "-r", "8", "-s", "8", "--clean",
                             "--tmp-dir", str(root / "curve-instances"), "-o", str(manifest)],
                            capture_output=True, text=True, errors="replace")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 shapes, 23 generated triangles, 1 without surface area" in result.stdout
    assert "1 prototypes, 2 placements, 24 prototype triangles, 48 placed triangles" in result.stdout
    data = json.loads(manifest.read_text(encoding="utf8"))
    assert [placement["transform"][13] for placement in data["instances"]] == [0, 1]
    extension(root / data["prototypes"][0]["file"], 0)

    source.write_text(
        'WorldBegin\nShape "curve" "string type" "ribbon" "point3 P" [0 0 0 1 0 0 2 0 0 3 0 0]\n',
        encoding="ascii",
    )
    result = subprocess.run([str(executable), str(source), "-o", str(root / "invalid-ribbon.bin")],
                            capture_output=True, text=True, errors="replace")
    assert result.returncode != 0 and "ribbon curves require a nonzero normal" in result.stderr


def run(executable, work):
    with scratch_directory(work) as root:
        assets = root / "assets"
        assets.mkdir()
        header = """ply
format binary_little_endian 1.0
element vertex 3
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float u
property float v
element face 1
property list uint8 int vertex_indices
property int face_indices
end_header
"""
        vertices = [(0, 0, 0, 0, 0, 1, 0, 0), (1, 0, 0, 0, 0, 1, 1, 0), (0, 1, 0, 0, 0, 1, 0, 1)]
        (assets / "face.ply").write_bytes(header.encode("ascii") +
                                        b"".join(struct.pack("<8f", *v) for v in vertices) +
                                        struct.pack("<B4i", 3, 0, 1, 2, 123))
        (assets / "geometry.pbrt").write_text(
            'Shape "plymesh" "string filename" "face.ply"\n'
            'Translate 0 0 1\n'
            'Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0]\n', encoding="ascii"
        )
        source = root / "source.pbrt"
        source.write_text(
            'Scale -1 1 1\nWorldBegin\n'
            'Material "diffuse" "rgb reflectance" [.2 .3 .4]\n'
            'ObjectBegin "plant"\nInclude "geometry.pbrt"\nObjectEnd\n'
            'AttributeBegin\nTransform [1 0 0 0 0 1 0 0 0 0 1 0 2 3 4 1]\n'
            'ObjectInstance "plant"\nAttributeEnd\nObjectInstance "plant"\n', encoding="ascii"
        )
        common = [str(executable), str(source), "--pbrt-root", str(assets), "-r", "8", "-s", "8",
                  "--no-visibility-bitmask", "--clean", "--tmp-dir", str(root / "tmp")]
        manifest = root / "instances.json"
        result = subprocess.run([*common, "--pbrt-instanced", "-o", str(manifest)],
                                capture_output=True, text=True, errors="replace", timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 prototypes, 2 placements, 2 prototype triangles, 4 placed triangles" in result.stdout
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert len(data["prototypes"]) == 1
        assert data["instances"] == [
            {"prototype": 0, "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1]},
            {"prototype": 0, "transform": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
        ]
        extension(root / data["prototypes"][0]["file"], 0, with_masks=False)

        output = root / "expanded.bin"
        result = subprocess.run([*common, "-o", str(output)], capture_output=True, text=True,
                                errors="replace", timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "triangles processed: 4" in result.stdout
        extension(output, 0, with_masks=False)

        (assets / "imported.pbrt").write_text(
            'Material "diffusetransmission" "rgb reflectance" [.3 .4 .5]\n'
            'Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "texture alpha" "mask"\n'
            'Translate 100 0 0\n', encoding="ascii"
        )
        source.write_text(
            'WorldBegin\nTranslate 1 0 0\nImport "imported.pbrt"\n'
            'Shape "trianglemesh" "point3 P" [0 0 1 1 0 1 0 1 1]\n', encoding="ascii"
        )
        output = root / "imported.bin"
        args = [*common[0:4], "--grid-layout", "0", "0", "0", "1", "4", "4", "4",
                "-s", "8", "--no-visibility-bitmask", "--clean", "--tmp-dir", str(root / "tmp"), "-o", str(output)]
        result = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=60)
        assert result.returncode != 0 and "alpha and displacement textures are unsupported" in result.stderr
        result = subprocess.run([*args, "--pbrt-diffuse-fallback"],
                                capture_output=True, text=True, errors="replace", timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "triangles processed: 2" in result.stdout
        extension(output, 0, with_masks=False)
        check_curve_bakes(executable, root)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
