"""Classify first hits in each joint GPIS bake, keeping the split plane fixed."""
import argparse
import json
import time

import numpy as np

from BakeLayerLOD import OUT, PROBES, VIEWS, cases
from SubpixelReference import _mesh, ray_z
from ValidateLayerCorrelation import MODELS, SEED, graph_for


def distances(state, path, model, ell, spp, size, seed=SEED):
    import falcor as f

    app, graph, gp = state
    opts = dict(seed=seed, sdfFile=str(path), sdfPrimaryDistance=True)
    if model == "lattice":
        # Do not let the minimum fitted correlation length change the anchor.
        opts["latticeBaseEll"] = f.float2(ell, 0.)
    gp.set_properties(opts)
    props = gp.properties
    if (not props["sdfPrimaryDistance"] or not props["sdfPrimaryAlbedo"] or
            props["tabulatedOctree"] or props["sdfGroundEnabled"]):
        raise ValueError(f"Invalid distance pass settings {path}")
    if model == "lattice":
        if props["latticeMode"] != 2 or props["latticeSpacingInEll"] != .5:
            raise ValueError("Unexpected lattice")
        np.testing.assert_allclose(props["latticeBaseEll"], (ell, 0.))
    result = np.empty((spp, size, size), dtype=np.float32)
    for d in result:
        app.frame()
        d[:] = graph.get_output("GPIS.color").to_numpy().reshape(size, size, 4)[..., 3]
    if not np.isfinite(result).all() or np.any((result != -1.) & (result <= 1.)):
        raise ValueError(f"Unexpected first-hit distances at {path}")
    return result


def check_l0(folder, model, front, rear, through):
    # Validate the new depth split against the previous three-pass experiment
    # when the same sample prefix is available.
    from ValidateLayerCorrelation import OUT as base
    src = base/f"{model}-{folder.name}.npz"
    if not src.exists():
        return
    with np.load(src) as ref:
        old = json.loads(str(ref["config"]))
        n = len(front)
        if old["seed"] != SEED or old["samples"] < n or old["size"] != front.shape[-1]:
            return
        rates = ref["rates"][:n]
        np.testing.assert_allclose(through.mean(axis=(1, 2)), rates[:, 2], atol=1.e-12)
        np.testing.assert_allclose(rear.mean(axis=(1, 2)), rates[:, 0]-rates[:, 2], atol=1.e-12)
        if old["samples"] == n:
            np.testing.assert_array_equal(through.sum(axis=0), ref["both"])
            np.testing.assert_array_equal((~front).sum(axis=0), ref["front"])
        print("  matched prior L0", src.name, flush=True)


def measure(state, folder, tag, model, ell, gap, dz, probe):
    spp, size, _ = dz.shape
    _, _, _, _, _, top, bottom, _ = _mesh()
    split = .5*(top+bottom-gap)
    camera_z = 5. if probe else 100.
    d = distances(state, folder/(tag+".gpis"), model, ell, spp, size)
    through = d < 0
    z = camera_z+d*dz
    rear = ~through & (z < split)
    front = ~through & ~rear
    if tag == "L0":
        check_l0(folder, model, front, rear, through)
    # Hits in the central half of the air gap would make the layer assignment suspect.
    ambiguous = ~through & (np.abs(z-split) < .25*(gap-(top-bottom)))
    counts = np.stack([v.reshape(8, spp//8, size, size).sum(axis=1, dtype=np.uint16)
                       for v in (front, rear, through)], axis=-1)
    out = dict(counts=counts, ambiguous=int(ambiguous.sum()))
    if probe and model == "lattice":
        back = distances(state, folder/(tag+"-back.gpis"), model, ell, spp, size) < 0.
        # All rays reaching the back must have identical outcomes in the
        # original and the back control. Preserve mismatches as a diagnostic.
        out.update(back_pass=int(back.sum()),
                   mismatch=int(np.count_nonzero((~front & back) != through)),
                   shuffled=int(np.count_nonzero(~front & ~np.roll(back, spp//2, axis=0))))
    return out


def run(model, probe, spp, resume, matched_level=None):
    size, camera_z, focal = (128, 5., 10000.) if probe else (192, 100., 1000.)
    if matched_level:
        size >>= matched_level
    dz = ray_z(size, size, camera_z, focal, SEED+np.arange(spp, dtype=np.uint32))
    state = None
    for name, sigma, ell, gap in PROBES if probe else VIEWS:
        folder = OUT/name
        dest = folder if not matched_level else folder/str(size)
        dest.mkdir(exist_ok=True)
        start = time.perf_counter()
        for level, method, tag in cases():
            if matched_level and level not in (0, matched_level):
                continue
            target = dest/f"{model}-{tag}.npz"
            grid = folder/(tag+".gpis")
            cfg = dict(name=name, model=model, level=level, method=method, ell=ell, sigma=sigma, gap=gap,
                       size=size, spp=spp, seed=SEED, mtime=grid.stat().st_mtime_ns, probe=probe)
            if model == "lattice" and method in ("gradient", "acf"):
                cfg["scale_cut_tolerance"] = 2.**-20
            if resume and target.is_file():
                with np.load(target) as prev:
                    if json.loads(str(prev["config"])) == cfg:
                        continue
            if state is None:
                state = graph_for(OUT, model, grid, size, probe)
            data = measure(state, folder, tag, model, ell, gap, dz, probe)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, config=json.dumps(cfg), **data)
            tmp.replace(target)
            f, r, t = data["counts"].sum(axis=(0, 1, 2))
            q = r/(r+t) if r+t else None
            print(f"{name} {model} {tag} q={q} through={t/(f+r+t):.5f} "
                  f"ambiguous={data['ambiguous']} mismatch={data.get('mismatch', '-')}", flush=True)
        print(f"Finished {name} {model} {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--part", choices=("probe", "view", "matched", "all"), default="all")
    parser.add_argument("--probe-spp", type=int, default=128)
    parser.add_argument("--view-spp", type=int, default=256)
    parser.add_argument("--matched-spp", type=int, default=512)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for part, spp in (("probe", args.probe_spp), ("view", args.view_spp), ("matched", args.matched_spp)):
        if args.part in (part, "all"):
            if spp < 8 or spp % 8 or spp > 65535:
                parser.error("Expected a positive multiple of 8 spp up to 65528")
            for lod in ((1,2,3,4) if part == "matched" else (None,)):
                for model in args.models:
                    run(model, part == "probe", spp, args.resume, lod)
