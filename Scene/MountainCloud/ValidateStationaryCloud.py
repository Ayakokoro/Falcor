"""Validate the stationary cloud LUT using the same Sunrise camera and density clipmap.

Run each mode in the Release Python environment, then AnalyzeStationaryCloud.py.
The reference pass reports only medium collisions. Its illuminated scene has
different scattering and includes terrain, so we compare lighting only within GPIS.
"""
import argparse
import json
from pathlib import Path

import falcor as f
import numpy as np

from RenderSunrise import ASSETS, SCENE, sunrise_graph

PT_SEED = 50318217
PRIMARY_SEED = 27409123
LIGHT_SEED = 6991734


def render(args):
    pt = args.mode == "pt"
    raw = args.mode in ("raw", "density")
    refine = args.mode == "density"
    regular = args.mode == "regular"
    width, height = args.width, args.width * 9 // 16
    count = args.samples or (1024 if pt else 512 if regular else 256)
    app = f.Testbed(width=width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = sunrise_graph(graph=app.create_render_graph("StationaryCloud"), seed=PT_SEED if pt else PRIMARY_SEED,
                          budget=0., coarse_pt=pt, opacity_only=pt, density_first=raw, refine_roots=refine,
                          band=3. if regular else 0., node_sigma=6. if regular else 0.)
    gp = graph.get_pass("GPIS")
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "Sunrise.pyscene")
    app.scene.camera.aspectRatio = width / height

    def frame():
        app.frame()
        pixels = graph.get_output("GPIS.color").to_numpy().reshape(height, width, 4)
        if not np.isfinite(pixels).all():
            raise RuntimeError("Non-finite render output")
        return pixels

    def capture(folder, name, samples):
        folder.mkdir(exist_ok=True, parents=True)
        depth = np.empty((samples, height, width), dtype=np.float32)
        for i in range(samples):
            depth[i] = frame()[:, :, 3]
        hit = depth >= 0
        if not (0 < hit.mean() < 1) or (depth[~hit] != -1).any() or np.array_equal(depth[0], depth[-1]):
            raise RuntimeError("Unexpected depth, hit mask or seed sequence")
        np.save(folder / name, depth)
        print(folder.name, name, samples, 'hit rate', hit.mean(), flush=True)
        return depth[0].copy()

    if pt:
        capture(args.output / "pt", "pilot", 64)
        capture(args.output / "pt", "depth", count)
        return

    for ell in args.ell:
        tag = f"{args.mode}-{str(ell).split('.')[1]}"
        common = dict(surfaceEnabled=False, cloudEnabled=True, cloudCorrelationLength=ell,
                      latticeSpacingInEll=.5, kernelRadiusInEll=3., sdfPrimaryNormals=True, seed=PRIMARY_SEED)
        for fitted in (False, True):
            gp.set_properties(dict(**common, cloudStationaryLUT=fitted))
            folder = args.output / (tag + ("-lut" if fitted else "-rice"))
            opts = gp.properties
            keys = ("fieldBandSigma", "latticeNodeSigma", "densityFirst", "refineDensityRoots",
                    "cloudStationaryLUT", "cloudCorrelationLength", "latticeSpacingInEll", "cloudExtinctionScale",
                    "clipmapResolution", "clipmapLevels", "surfaceEnabled", "cloudEnabled", "seed")
            settings = {k: opts[k] for k in keys}
            assert opts["cloudStationaryLUT"] == fitted and opts["densityFirst"] == raw
            assert opts["refineDensityRoots"] == refine
            assert opts["fieldBandSigma"] == (3. if regular else 0.) and opts["latticeNodeSigma"] == (6. if regular else 0.)
            first = capture(folder, "depth", count)
            (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
            if not fitted:
                baseline = first
            elif np.array_equal(baseline, first):
                raise RuntimeError("Toggling the LUT did not change any depth")
            if regular and args.batches:
                gp.set_properties(dict(sdfPrimaryNormals=False, seed=LIGHT_SEED))
                rgb = np.zeros((args.batches, height, width, 3), dtype=np.float64)
                for batch in rgb:
                    for _ in range(8):
                        batch += frame()[:, :, :3]
                rgb /= 8.
                if rgb.max() <= 0.:
                    raise RuntimeError("Empty radiance")
                np.save(folder / "rgb", rgb.astype(np.float32))
                print(folder.name, "lighting", args.batches * 8, flush=True)
        # Invalidate the baked field or GPU decode table on changing the mapping.
        gp.set_properties(dict(**common, cloudStationaryLUT=False))
        if not np.array_equal(baseline, frame()[:, :, 3]):
            raise RuntimeError("Rice depth did not return after restoring the original mapping")
        print(tag, "Rice -> LUT -> Rice exact replay passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pt", "regular", "predecoded", "raw", "density"),
                        help="Use predecoded vs raw to isolate interpolation order with no tree or root refinement.")
    parser.add_argument("--ell", nargs="+", type=float, choices=(.052, .0065), default=(.052, .0065))
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--samples", type=int, help="Primary samples, excluding PT pilot")
    parser.add_argument("--batches", type=int, default=16, help="Number of eight-frame lighting batches")
    parser.add_argument("--output", type=Path, default=ASSETS / "stationary-lut")
    args = parser.parse_args()
    if args.width < 16 or args.width % 16 or (args.samples is not None and args.samples < 2) or args.batches < 0 or args.batches == 1:
        parser.error("Use a positive width divisible by 16, at least two samples, and either zero or two or more batches.")
    render(args)
