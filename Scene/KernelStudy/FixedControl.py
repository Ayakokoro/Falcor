"""Render a material-free Macrofacet fixed-Delta control for the Knot kernel study.

Run MakeKernels.py first. With --prepare-only only NumPy and the Release
blosc.dll are required. Rendering also needs the Falcor Python bindings.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "build/kernel-study"
KINDS = ("medium", "surface")
sys.path.insert(0, str(HERE.parent / "TungstenGPIS"))
from CheckLOD import FILE, OBJECT, blosc, require
from PrepareDragonScale import encode_sigma


def write_gpis(stream, data, dll):
    """Map the zero-angle single-kernel control onto the tabulated GPIS format."""
    u = np.asarray(data["u"], dtype=np.float32)
    theta = data["theta"]
    require(u.ndim == 3 and min(u.shape) >= 2 and np.isfinite(u).all(), "Invalid mean grid")
    require(theta.shape == u.shape and not np.any(theta), "Expected a zero-angle *_one field")
    origin = np.asarray(data["origin_xyz"], dtype=np.float32)
    require(origin.shape == (3,) and np.isfinite(origin).all(), "Invalid origin")
    step, sigma, ell = (np.float32(data[k].item()) for k in ("spacing", "amplitude", "ell_short"))
    require(np.isfinite([step, sigma, ell]).all() and step > 0 and sigma > 1.001e-12 and ell > 0,
            "Invalid spacing, amplitude, or correlation length")

    # cloudpair stores mu / sigma. The tabulated format stores mu itself in
    # FP16, with constant sigma and ell represented by singleton FP32 grids.
    mean = np.ascontiguousarray(u * sigma, dtype="<f2")
    require(np.isfinite(mean).all(), "Mean outside the FP16 range")
    stream.write(FILE.pack(0x31535047, 1, 0.))
    stream.write(OBJECT.pack(*mean.shape[::-1], 1, 1, 1, 1, 1, 1,
                             *origin, step, ell, ell, 1., 1., 1., 1., 0., 0))
    for grid in (mean, np.full((1, 1, 1), sigma, "<f4"), np.full((1, 1, 1), ell, "<f4")):
        for z in range(0, len(grid), 8):
            stream.write(encode_sigma(grid[z:z+8], dll))
    return float(np.max(np.abs(mean.astype(np.float32) / sigma - u)))


def measure(args, fields):
    import falcor as f

    w = args.width
    args.output.mkdir(exist_ok=True, parents=True)
    app = f.Testbed(width=w, height=w, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("KernelFixed")
    gp = graph.create_pass("GPIS", "MacrofacetGPISPass", dict(
        sdfFile=str(fields[0][1]), seed=args.seed, tracking="fixed", tabulatedOctree=args.band > 0,
        tabulatedOctreeSigma=args.band or 3., tabulatedOctreeLeafSize=1,
        sdfPrimaryAlbedo=True, sdfPrimaryDistance=True, sdfGroundEnabled=False,
        sdfSunEnabled=False, useRussianRoulette=False, maxBounces=0))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(HERE / "Knot.pyscene")
    app.scene.camera.aspectRatio = 1.
    for i, (kind, path, error) in enumerate(fields):
        if i:
            gp.set_properties(dict(sdfFile=str(path), seed=args.seed))
        settings = gp.properties
        require(settings["tracking"] == "fixed" and settings["sdfPrimaryAlbedo"]
                and settings["sdfPrimaryDistance"], "Unexpected Macrofacet settings")
        counts = np.zeros((w, w), dtype=np.uint32)
        frame_counts = []
        for j in range(args.spp):
            app.frame()
            depth = graph.get_output("GPIS.color").to_numpy().reshape(w, w, 4)[..., 3]
            require(np.isfinite(depth).all() and np.all((depth == -1) | (depth >= 0)),
                    f"Invalid Macrofacet depth for {kind} at sample {j + 1}")
            hit = depth >= 0
            counts += hit
            frame_counts.append(hit.sum())
            if j == 0 or (j + 1) % 128 == 0:
                print(kind, "fixed", j + 1, round(float(hit.mean()), 6), flush=True)
        probability = counts.astype(np.float32) / args.spp
        target = args.output / f"{kind}_macro.npz"
        np.savez_compressed(target, hit=probability, frame_counts=frame_counts, width=w, spp=args.spp,
                            seed=args.seed, band=args.band, tracking="fixed", max_u_error=error)
        print("Saved", target, "coverage", float(probability.mean()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--spp", type=int, default=256)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--band", type=float, default=3.)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.width < 1 or args.spp < 1 or not 0. <= args.band < float("inf"):
        parser.error("Use positive width and spp and a finite, nonnegative band")
    dll = blosc()
    fields = []
    for kind in args.kinds:
        path = ROOT / "fields" / f"{kind}_one.gpis"
        with np.load(path.with_suffix(".npz")) as data, path.open("wb") as stream:
            error = write_gpis(stream, data, dll)
        print("Prepared", path, "max |delta u|", error, flush=True)
        fields.append((kind, path, error))
    if not args.prepare_only:
        measure(args, fields)


if __name__ == "__main__":
    main()
