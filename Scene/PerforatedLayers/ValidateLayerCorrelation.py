"""Measure first-hit probabilities with one GP spanning two perforated plates."""
import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np

from SubpixelReference import _mesh


OUT = Path(__file__).resolve().parents[2] / "build/PerforatedLayers/correlation"
H = 1 / 90  # Both faces on the axial grid, 20 cells per plate.
SEED = 291246
MODELS = ("lattice", "macrofacet")
PARTS = ("front", "back", "both")
# name, standard deviation, correlation length, center separation
FIXED_GAP = (("r05", .020, 1.4, .7), ("r1", .020, .7, .7), ("r2", .020, .35, .7),
             ("r4", .020, .175, .7), ("native", .002, .045, .7))
FIXED_ELL = (FIXED_GAP[0], ("d14", .020, 1.4, 1.4), ("d28", .020, 1.4, 2.8),
             ("d56", .020, 1.4, 5.6))
PROBES = FIXED_GAP + FIXED_ELL[1:]
VIEWS = (("original", .002, .045, .7), ("short", .020, .175, .7), ("long", .020, 1.4, .7))


def box_sdf(x, y, rect):
    x0, y0, x1, y1 = rect
    u, v = np.maximum(x0-x, x-x1), np.maximum(y0-y, y-y1)
    return np.hypot(u.clip(min=0), v.clip(min=0)) + np.minimum(np.maximum(u, v), 0)


def fields(probe, solid_back=False, gap=.7):
    vertices, _, outline, holes, rear, top, bottom, rear_top = _mesh()
    rear_bottom = vertices[:, 2].min()
    np.testing.assert_allclose([top-bottom, rear_top-rear_bottom, top-rear_top], [2/9, 2/9, .7])
    # A restricted ray through the exact side of a rectangular aperture sees
    # the distance to an interval, zero over the complete thickness.
    rear_top, rear_bottom = top-gap, bottom-gap
    n = 2 if probe else 108
    axis = np.arange(-n, n+1) * H
    z0 = rear_bottom - 18*H
    z = (z0 + np.arange(57 + round(gap/H))*H)[:, None, None]
    x, y = axis[None, :], axis[:, None]

    def plate(rect, zmin, zmax, perforated):
        side = box_sdf(x, y, rect)
        if perforated:
            for hole in holes:
                side = np.maximum(side, -box_sdf(x, y, hole))
        if probe:
            side.fill(0.)
        axial = np.maximum(zmin-z, z-zmax)
        # Exact signed distance to the extrusion of a perforated rectangle.
        sdf = np.hypot(side.clip(min=0), axial.clip(min=0)) + np.minimum(np.maximum(side, axial), 0)
        sdf[np.abs(sdf) < 1.e-9] = 0
        return np.ascontiguousarray(sdf, dtype="<f2")

    front = plate(outline, bottom, top, True)
    back = plate(rear, rear_bottom, rear_top, not solid_back)
    return (-n*H, -n*H, z0), dict(front=front, back=back, both=np.minimum(front, back))


def write_field(path, origin, mean, sigma, ell):
    # Same uncompressed Blosc framing as TungstenGPIS/TestMacrofacet.py.
    # Exactly one object and identical AABB for all three runs preserve the
    # per-ray random stream and the lattice origin when removing a plate.
    with path.open("wb") as fp:
        fp.write(struct.pack("<IIf9I11fI", 0x31535047, 1, -2., *mean.shape[::-1],
                             1, 1, 1, 1, 1, 1, *origin, H, ell, ell, 1., 1., 1., .4, 0., 0))
        for grid in (mean, np.array([sigma], dtype="<f4"), np.array([ell], dtype="<f4")):
            for i in range(0, len(grid), 8):
                block = grid[i:i+8]
                n = block.nbytes
                fp.write(struct.pack("<I4B3I", n+16, 2, 1, 2, block.itemsize, n, n, n+16))
                fp.write(block.tobytes())


def graph_for(folder, model, path, size, probe):
    import falcor as f
    app = f.Testbed(width=size, height=size, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = app.create_render_graph("LayerCorrelation")
    props = dict(sdfFile=str(path), seed=SEED, tabulatedOctree=False, sdfGroundEnabled=False,
                 sdfPrimaryAlbedo=True)
    if model == "lattice":
        props.update(latticeMode=2, latticeSpacingInEll=.5, kernelRadiusInEll=3.,
                     latticeBaseEll=f.float2(0., 0.))
    kind = "LatticeGPISPass" if model == "lattice" else "MacrofacetGPISPass"
    gp = graph.create_pass("GPIS", kind, props)
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    scene = folder/("edge.pyscene" if probe else "plates.pyscene")
    scene.write_text(f"""camera = Camera()
camera.position = float3(0, 0, {5 if probe else 100})
camera.target = float3(0, 0, 0)
camera.up = float3(0, 1, 0)
camera.focalLength = {10000 if probe else 1000}.
camera.frameHeight = 24.
sceneBuilder.addCamera(camera)
""", encoding="utf-8")
    app.load_scene(scene)
    app.scene.camera.aspectRatio = 1.
    app.frame()
    return app, graph, gp


def capture(state, path, frames, size):
    app, graph, gp = state
    gp.set_properties(dict(seed=SEED, sdfFile=str(path)))
    props = gp.properties
    if not props["sdfPrimaryAlbedo"] or props["tabulatedOctree"] or props["sdfGroundEnabled"]:
        raise ValueError("Unexpected primary ray settings")
    if "latticeMode" in props and (props["latticeMode"] != 2 or props["latticeSpacingInEll"] != .5):
        raise ValueError("Unexpected lattice configuration")
    passed = np.empty((frames, size, size), dtype=bool)
    for i in range(frames):
        app.frame()
        mask = graph.get_output("GPIS.color").to_numpy().reshape(size, size, 4)[..., 3]
        if not np.all((mask == 0) | (mask == 1)):
            raise RuntimeError("Expected binary primary hits")
        passed[i] = mask == 0
    if np.array_equal(passed[0], passed[-1]) or passed.all() or not passed.any():
        raise RuntimeError(f"Invalid/repeated mask for {path}")
    return passed


def run(folder, probe, model, size, samples, resume):
    state = None
    for name, sigma, ell, gap in PROBES if probe else VIEWS:
        key = model+"-"+name
        target = folder/(key+".npz")
        cfg = dict(model=model, name=name, probe=probe, size=size, samples=samples, sigma=sigma,
                   ell=ell, gap=gap, step=H, seed=SEED, spacing_in_ell=.5, octree=False)
        if resume and target.is_file():
            with np.load(target) as saved:
                if json.loads(str(saved["config"])) == cfg:
                    print("Reusing", key, flush=True)
                    continue
        start = time.perf_counter()
        origin, grids = fields(probe, name == "original", gap)
        masks = {}
        for part in PARTS:
            path = folder/f"{name}-{part}.gpis"
            write_field(path, origin, grids[part], sigma, ell)
            if state is None:
                state = graph_for(folder, model, path, size, probe)
            masks[part] = capture(state, path, samples, size)
            print(f"{key} {part} transmission {masks[part].mean():.6f}", flush=True)
        front, back, both = (masks[p] for p in PARTS)
        separate = front & back
        # Macrofacet uses a common optical-depth threshold in the three runs.
        # Only Lattice should reproduce the intersection of single-plate passes.
        invalid = np.count_nonzero(both & ~separate)
        mismatch = np.count_nonzero(both != separate)
        if invalid or (model == "lattice" and mismatch):
            raise ValueError(f"{key} inconsistent hits: {invalid=}, {mismatch=}")
        counts = {k: v.sum(axis=0, dtype=np.uint32) for k, v in masks.items()}
        rates = np.stack([masks[k].mean(axis=(1, 2)) for k in PARTS], axis=1)
        # At the homogeneous edge only, replay the isolated back plate with
        # a disjoint frame seed for each ray. The marginals are unchanged.
        if probe and model == "lattice":
            independent = front & np.roll(back, samples//2, axis=0)
            counts["shuffled"] = independent.mean(axis=(1, 2))
        np.savez_compressed(target, **counts, config=json.dumps(cfg), rates=rates, mismatch=mismatch)
        print(f"{key} P(back hit | front clear) = {1-both.sum()/front.sum():.6f}, "
              f"{time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--part", choices=("probe", "view", "all"), default="all")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--probe-spp", type=int, default=128)
    parser.add_argument("--view-spp", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.probe_spp, args.view_spp) < 2:
        parser.error("Use at least two samples")
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for part, size, samples in (("probe", 128, args.probe_spp), ("view", 192, args.view_spp)):
        if args.part in ("all", part):
            for model in args.models:
                run(folder, part == "probe", model, size, samples, args.resume)
