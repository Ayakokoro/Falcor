"""CPU, mesh bake and optional headless GPU checks for JGP1."""
import argparse
import ctypes as ct
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

from Generate import HERE, write_png, linear, display
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import JointGPIS as joint


def check_fit():
    # Exact trilinear values and derivatives on an asymmetric domain.
    rng = np.random.default_rng(354)
    z, y, x = np.mgrid[0:5, 0:7, 0:6]
    points = rng.uniform(0., (5., 6., 4.), size=(1000, 3))
    s, t, u = points.T
    actual = joint.evaluate(3*x*y*z + 2*x - 5*z, points, .5)
    expected = np.column_stack((3*s*t*u + 2*s - 5*u, 6*t*u+4, 6*s*u, 6*s*t-10))
    np.testing.assert_allclose(actual, expected, atol=1.e-11)

    # All eight slope/value features influence RGB, including off-diagonal Q.
    features = rng.normal(0., .4, size=(2048, 8))
    features[:, 2] += .6*features[:, 1]
    coeff = rng.uniform(-.8, .8, (9, 3))
    target = np.column_stack((np.ones(len(features)), features)) @ coeff
    area = rng.uniform(.05, 1., len(features))
    pos = rng.uniform(.2, .8, (len(features), 3)) + 1.
    rgb = 1./(1. + np.exp(-target))

    def batch():
        for part in (slice(None, 900), slice(900, None)):
            yield pos[part], area[part], features[part], rgb[part]

    keys, p, m = joint.fit_nodes(batch, (4, 5, 6), 1., ridge=1.e-8)
    assert len(keys) == 8 and np.max(abs(p[:, 5])) > .1
    np.testing.assert_allclose(m[:, 3:30], np.tile(coeff.ravel(), (8, 1)), atol=3.e-6)
    assert np.max(abs(m[:, 30:])) < .0001
    control_keys, control_p, control_m = joint.fit_nodes(batch, (4, 5, 6), 1., coupled=False)
    np.testing.assert_array_equal(control_keys, keys)
    np.testing.assert_array_equal(control_p, p)
    np.testing.assert_array_equal(control_m[:, :3], m[:, :3])
    assert not np.any(control_m[:, 6:30]) and np.max(control_m[:, 30:33]) > .1

    # A pair of surfaces at the same XZ but different Y, with no useful
    # geometric features. Only the interpolated intercept can separate them.
    pos = np.array([[1., .75, 1.], [1., 1.25, 1.]])
    rgb = np.array([[.03, .2, .73], [.9, .5, .1]])

    def faces():
        yield pos, np.ones(2), np.zeros((2, 8)), rgb

    def error(penalty):
        keys, _, m = joint.fit_nodes(faces, (3, 3, 3), 1., projection=penalty)
        ids, basis = joint.corners(pos, np.array([3, 3, 3]))
        logits = np.zeros((27, 3))
        logits[keys] = m[:, 3:6]
        val = (basis.prod(2)[..., None]*logits[ids]).sum(1)
        return abs(1./(1.+np.exp(-val))-rgb).mean()

    assert error(.005) < .01 and error(None) > .1
    print("Fit, derivatives, projection, covariance and split regression passed", flush=True)


def read_grid(path):
    dll = ct.CDLL(str(joint.BIN / ("blosc.dll" if sys.platform == "win32" else "libblosc.so")))
    dll.blosc_decompress_ctx.argtypes = (ct.c_char_p, ct.c_void_p, ct.c_size_t, ct.c_int)
    with path.open("rb") as source:
        tag, count, _ = joint.FILE.unpack(source.read(joint.FILE.size))
        assert tag == b"JGP1" and count == 1
        obj = joint.OBJECT.unpack(source.read(joint.OBJECT.size))
        active, band, bg, short, long = joint.JOINT.unpack(source.read(joint.JOINT.size))
        dims = np.array(obj[:3])
        extent = (dims+3)//4

        def frames(n, stride, dtype):
            values = np.empty((n, stride), dtype)
            for start in range(0, n, joint.CHUNK):
                a = values[start:start+joint.CHUNK]
                size, = struct.unpack("<I", source.read(4))
                packed = source.read(size)
                assert dll.blosc_decompress_ctx(packed, a.ctypes.data, a.nbytes, 1) == a.nbytes
            return values

        pages = frames(int(extent.prod()), 5, "<u4")
        geo = frames(active, 16, "<f4")
        mat = frames(active, 36, "<f2")
        assert not source.read(1)
    assert np.isfinite(geo).all() and np.isfinite(mat).all()
    lo, hi = obj[13:15]
    for diag, extra, bound in [(4, 12, short), (8, 14, long)]:
        q = np.column_stack((geo[:, diag:diag+4], geo[:, extra:extra+2]))
        eig = np.linalg.eigvalsh(joint.precision_matrix(q).astype(float))
        assert np.min(eig) > hi**-2 and np.max(eig) < bound**-2 and bound >= lo
        assert np.all(eig[:, 2] < geo[:, 3].astype(float)**-2)

    # An independent slot/rank decoder. Includes both 32-bit words and
    # partial bricks on all three upper edges.
    index = np.full(tuple(dims[::-1]), -1, np.int64)
    negative = np.zeros_like(index, bool)
    previous = 0
    for block, row in enumerate(pages):
        assert row[0] == previous
        x0, y0, z0 = np.unravel_index(block, tuple(extent[::-1]))[::-1]
        for word in range(2):
            bits = int(row[1+word])
            interior = int(row[3+word])
            assert not (bits & interior)
            mask = bits | interior
            while mask:
                bit = mask & -mask
                slot = word*32 + bit.bit_length()-1
                x, y, z = 4*x0+slot%4, 4*y0+(slot//4)%4, 4*z0+slot//16
                if bit & bits:
                    index[z, y, x] = previous
                    previous += 1
                else:
                    negative[z, y, x] = True
                mask ^= bit
    assert previous == active
    mu = np.where(negative, -1., 1.)*(band+1)*bg
    sigma = np.full_like(mu, bg)
    kept = index >= 0
    mu[kept] = geo[index[kept], 0]
    sigma[kept] = geo[index[kept], 1]
    # Every mixed or in-band cell must have all eight real corners.
    positive, negative = mu > band*sigma, mu < -band*sigma

    def complete(grid):
        return np.lib.stride_tricks.sliding_window_view(grid, (2, 2, 2)).all((-1, -2, -3))

    assert np.all(complete(kept) | complete(positive) | complete(negative))
    return index, mu, geo, mat


def box(folder, source):
    """A closed rotated box with six different face colours from a shared texture."""
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler("xyz", [22., -17., 33.], degrees=True).as_matrix()
    size = np.array([.68, .56, .46])
    vertices = (2*joint.CORNERS-1)*size @ r.T
    patches = np.array([[225, 30, 40], [32, 162, 71], [50, 78, 220],
                        [224, 130, 35], [31, 167, 212], [207, 59, 183]], np.uint8)
    atlas = np.broadcast_to(np.repeat(patches, 4, axis=0), (4, 24, 3))
    png = source / "six.png"
    obj = source / "box.obj"
    write_png(png, atlas)
    with obj.open("w", encoding="utf8") as file:
        for point in vertices:
            print("v", *point, file=file)
        for i in range(6):
            print("vt", (i+.5)/6., .5, file=file)
        for i in range(6):
            axis, side = divmod(i, 2)
            a, b = 1 << ((axis+1)%3), 1 << ((axis+2)%3)
            if not side:
                a, b = b, a
            base = side << axis
            for face in ((0, a, a+b), (0, a+b, b)):
                print("f", *(f"{v+base+1}/{i+1}" for v in face), file=file)
    stream = source / "box.jsm"
    joint.extract(obj, stream, 81, 40, 16, .13, png)
    origin, fine_h, fine, samples = joint.observations(stream)
    actual = samples[:, 9].sum(dtype=float)
    target = 8.*np.dot(size, np.roll(size, 1))
    np.testing.assert_allclose(actual, target, rtol=2.e-6)
    np.testing.assert_allclose((samples[:, 3:6]*samples[:, 9:10]).sum(0, dtype=float), 0., atol=1.e-6)
    np.testing.assert_allclose(np.abs(samples[:, 3:6] @ r).max(axis=1), 1., atol=1.e-6)
    del fine, samples
    paths = []
    for n in (41, 21):
        path = folder / f"box-{n}.gpis"
        stats = joint.bake(path, stream, n)
        print(stats, flush=True)
        assert stats["gpu_parameter_bytes"] < .4 * stats["dense_parameter_bytes"]
        index, mu, geo, mat = read_grid(path)
        assert index[n//2, n//2, n//2] == -1 and mu[n//2, n//2, n//2] < 0.
        assert index[0, 0, 0] == -1 and mu[0, 0, 0] > 0.
        assert abs(geo[:, [7, 11, 12, 13, 14, 15]]).max() > 1.
        paths.append(path)
    # Subsequent GPU work has no source OBJ or PNG available.
    return paths, r, size, linear(patches)


def check_gpu(folder, assets):
    import falcor as f
    from RenderGPIS import SEED, FIELD, setup, view
    from RenderJoint import SCENE

    paths, rot, size, colours = assets
    w = h = 64
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    app.load_scene(SCENE)
    camera = app.scene.camera
    for macro in (False, True):
        graph = app.create_render_graph(f"box-{macro}")
        gp, _ = setup(graph, macro=macro, field=paths[0], raw=True, depth=True)
        app.render_graph = graph

        def frame(**options):
            gp.set_properties(dict(seed=SEED, **options))
            app.frame()
            a = graph.get_output("GPIS.color").to_numpy().reshape(h, w, 4).copy()
            assert np.isfinite(a).all()
            return a

        def face(i):
            dim, side = divmod(i, 2)
            camera.position = f.float3(*(rot[:, dim]*(8.*(2*side-1))))
            camera.target = f.float3(0.)
            camera.up = f.float3(*rot[:, (dim+1)%3])
            camera.frameHeight = 24.
            camera.focalLength = 24.*8./1.95
            camera.aspectRatio = 1.

        for path in paths:
            gp.set_properties({"sdfFile": str(path)})
            for i, expected in enumerate(colours):
                face(i)
                average = frame(jointMaterialMode=0)
                joint_image = frame(jointMaterialMode=1)
                noisy = frame(jointMaterialMode=2)
                np.testing.assert_array_equal(average[..., 3], joint_image[..., 3])
                np.testing.assert_array_equal(average[..., 3], noisy[..., 3])
                centre = joint_image[27:37, 27:37]
                assert np.all(centre[..., 3] > 0.)
                np.testing.assert_allclose(centre[..., :3].mean((0, 1)), expected, atol=.015)
                assert abs(centre[..., 3].mean() - (8.-size[i//2])) < .035
                write_png(folder / f"{path.stem}-{'macro' if macro else 'lattice'}-{i}.png", display(joint_image))
            print("six faces and invariant depth passed", path.name, "macro" if macro else "lattice", flush=True)

        # Exercise shader variant changes and both legacy and new asset bindings.
        face(3)
        a = frame(sdfFile=str(paths[0]), jointMaterialMode=1)
        if not macro:
            d = frame(jointRaySpacing=True)
            np.testing.assert_allclose(d[27:37, 27:37, :3].mean((0, 1)), colours[3], atol=.015)
            np.testing.assert_array_equal(d[..., 3], frame(jointMaterialMode=0)[..., 3])
            np.testing.assert_array_equal(a, frame(jointRaySpacing=False, jointMaterialMode=1))
        view(camera, -45., aspect=1.)
        legacy = frame(sdfFile=str(FIELD))
        assert np.any(legacy[..., 3] > 0.)
        face(3)
        np.testing.assert_array_equal(a, frame(sdfFile=str(paths[0]), jointMaterialMode=1))
        for bad in (dict(jointMaterialMode=3), dict(tabulatedOctreeSigma=5.)):
            try:
                gp.set_properties(bad)
            except f.RuntimeError:
                pass
            else:
                raise AssertionError(f"Accepted {bad}")
        with tempfile.TemporaryDirectory(dir=folder) as td:
            truncated = Path(td) / "broken.gpis"
            truncated.write_bytes(paths[0].read_bytes()[:-15])
            try:
                gp.set_properties({"sdfFile": str(truncated)})
            except f.RuntimeError as error:
                assert "Truncated" in str(error)
            else:
                raise AssertionError("Accepted incomplete material payload")
        np.testing.assert_array_equal(a, frame())
        # NEE, shadow rays and continuation exercise the conditioned flight.
        lit = dict(sdfPrimaryAlbedo=False, sdfPrimaryDistance=False, sdfSunEnabled=True,
                   sdfSunDirection=f.float3(*rot[:, 1]), sdfDirectOnly=False)
        if macro:
            lit["maxBounces"] = 2
        image = frame(**lit)
        assert image[27:37, 27:37, :3].mean() > .02
        print("reload, invalid assets, lighting and continuation passed", macro, flush=True)


def check_control(folder):
    for n in (201, 101, 51):
        file = f"Joint-{n}.gpis"
        index, mu, geo, mat = read_grid(HERE / file)
        other_index, other_mu, other_geo, other_mat = read_grid(folder / file)
        np.testing.assert_array_equal(index, other_index)
        np.testing.assert_array_equal(mu, other_mu)
        np.testing.assert_array_equal(geo, other_geo)
        np.testing.assert_array_equal(mat[:, :3], other_mat[:, :3])
        assert not np.any(other_mat[:, 6:30]) and np.any(mat[:, 6:30])
        print("Identical sparse geometry and mean colours, independent control verified", file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--independent", type=Path, help="Check against a second bake with uncoupled albedo")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "build/JointGrid/box")
    args = parser.parse_args()
    check_fit()
    if args.independent:
        check_control(args.independent)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        assets = box(args.output.resolve(), Path(temporary))
    if args.gpu:
        check_gpu(args.output, assets)
    print("Joint grid checks passed", flush=True)


if __name__ == "__main__":
    main()
