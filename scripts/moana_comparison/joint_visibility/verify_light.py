"""Check the three PBRT sun vectors and radiant scale on Lambertian plates."""
import json
import os
import subprocess
import numpy as np
import OpenEXR
from reference import HERE, REPO, CASES, directions


def run():
    work = HERE / "calibration"
    work.mkdir(exist_ok=True)
    exe = REPO / "build/moana-batch-pbrt/moana-pbrt.exe"
    dlls = ["E:/syc/dyagn/build/vcpkg_installed/x64-windows/bin",
            str(REPO / "LargeSceneVoxelization/build/Release")]
    normals = np.array([[0.,1.,0.], [0.4,1.,0.], [0.,1.,0.25]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    results = {}
    refs = directions()[1:]
    assert np.all(normals @ refs.T > 0)
    for i, n in enumerate(normals):
        u = np.cross(n, [0., 0., 1.])
        u /= np.linalg.norm(u)
        v = np.cross(n,u)
        p = np.array([1984., 20., -99.]) + 5000 * np.array([-u-v, u-v, u+v, -u+v])
        plate = work / f"plane-{i}.pbrt"
        plate.write_text('WorldBegin\nMaterial "diffuse" "rgb reflectance" [ 0.5 0.5 0.5 ]\n'
                         'Shape "trianglemesh" "integer indices" [ 0 1 2 0 2 3 ] "point3 P" [ ' +
                         " ".join(format(x, ".9g") for x in p.ravel()) + ' ]\n')
        entries = work / f"entries-{i}.txt"
        entries.write_text(str(plate) + "\n")
        env = dict(os.environ, MOANA_ENTRIES=str(entries), MOANA_PBRT=str(work),
                   PATH=os.pathsep.join([*dlls, os.environ["PATH"]]))
        scenes = []
        for label in CASES:
            scene = work / f"{label}-{i}.pbrt"
            original = HERE / ("pbrt-" + label + ".pbrt")
            scene.write_text(original.read_text().replace(
                original.with_suffix(".exr").as_posix(), scene.with_suffix(".exr").as_posix()
            ).replace("736 864 352 448", "792 808 392 408"))
            scenes.append(scene)
        with (work / f"check-{i}.log").open("wb") as file:
            subprocess.run([exe, "--render-coord-sys", "world", "--nthreads", "4", *scenes],
                           env=env, cwd=work, stdout=file, stderr=subprocess.STDOUT, check=True)
        for label, d, scene in zip(CASES, refs, scenes):
            rgb = OpenEXR.File(str(scene.with_suffix(".exr"))).channels()["RGB"].pixels
            assert np.isfinite(rgb).all() and rgb.shape == (16, 16, 3)
            expected = 0.5 * (n @ d)
            measured = rgb.mean((0,1), dtype=float)
            y = measured @ [0.2126, 0.7152, 0.0722]
            results.setdefault(label, []).append(dict(
                normal=n.tolist(), expected=expected, rgb=measured.tolist(), y=y,
                relative_error=float(y / expected - 1)))
    (HERE / "calibration.json").write_text(json.dumps(results, indent=2) + "\n")
    max_error = max(abs(z["relative_error"]) for group in results.values() for z in group)
    print(f"Maximum relative luminance error on the nine plates: {100*max_error:.5f}%")
    assert max_error < 0.005


if __name__ == "__main__":
    run()
