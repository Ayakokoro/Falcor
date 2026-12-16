"""Cloud-only Sunrise. Change the ray lattice without changing the clipmap or GP parameters.

Run in the Falcor Release Python environment from the project root.
    python -B Scene/MountainCloud/BenchmarkCloudSpacing.py timing --ell .052
    python -B Scene/MountainCloud/BenchmarkCloudSpacing.py timing --ell .0065
Repeat with 'quality' in place of 'timing' to measure transmission and lighting.
"""
import argparse
import json
import math
from pathlib import Path

import falcor as f
import numpy as np

from BenchmarkSunrise import capture_ms
from RenderSunrise import ASSETS, SCENE, sunrise_graph


def setup(width, ell):
    height = width * 9 // 16
    app = f.Testbed(width=width, height=height, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph = sunrise_graph(graph=app.create_render_graph("CloudSpacing"), resolution=129, levels=3,
                          budget=0., band=3., node_sigma=6.)
    gp = graph.get_pass("GPIS")
    gp.set_properties(dict(surfaceEnabled=False, cloudEnabled=True, cloudCorrelationLength=ell,
                           kernelRadiusInEll=3., latticeSpacingInEll=.5, randomLatticePhase=False))
    graph.mark_output("GPIS.color")
    app.render_graph = graph
    app.load_scene(SCENE / "Sunrise.pyscene")
    app.scene.camera.aspectRatio = width / height
    app.frame()
    props = gp.properties
    for key, expected in dict(surfaceEnabled=False, cloudEnabled=True, correlationLength=.04,
                              cloudCorrelationLength=ell, densityFirst=False, randomLatticePhase=False,
                              fieldBandSigma=3., latticeNodeSigma=6., useRussianRoulette=True,
                              sdfSunEnabled=True, clipmapUpdateBudgetMs=0., clipmapResolution=129,
                              clipmapLevels=3, kernelRadiusInEll=3.).items():
        if not np.isclose(props[key], expected):
            raise RuntimeError(f"Unexpected {key} = {props[key]}")
    return app, graph, gp


def cases(ell):
    # The disabled terrain also participates in the shader's minimum length.
    minimum = min(.04, ell)
    baseline = .5 * minimum / ell
    for q in sorted({baseline, .25, .5, .625, .75, .875, 1., 1.25, 1.5}):
        yield dict(q=q, setting=q * ell / minimum, delta=q * ell, baseline=q == baseline)


def configure(gp, item, primary, seed):
    gp.set_properties(dict(latticeSpacingInEll=item["setting"], sdfPrimaryNormals=primary, seed=seed))
    opts = gp.properties
    actual = opts["latticeSpacingInEll"] * min(opts["correlationLength"], opts["cloudCorrelationLength"])
    if not math.isclose(actual, item["delta"], rel_tol=1e-5) or opts["sdfPrimaryNormals"] != primary:
        raise RuntimeError("Unexpected spacing or output mode")


def timing(args, folder):
    app, graph, gp = setup(args.width, args.ell)
    items = list(cases(args.ell))
    for _ in range(32):
        app.frame()
    for i in range(args.rounds):
        order = items if i % 2 == 0 else items[::-1]
        for item in order:
            for stage in (("primary", "full") if i % 2 == 0 else ("full", "primary")):
                configure(gp, item, stage == "primary", 20261024 + 1000 * i)
                # capture_ms excludes the first dispatch rebuilding the node bounds.
                ms = capture_ms(app, args.frames)
                row = item.setdefault(stage, dict(times=[], medians=[]))
                row["times"].extend(ms)
                row["medians"].append(float(np.median(ms)))
                row["p10"], row["ms"], row["p90"] = np.percentile(row["times"], [10, 50, 90]).tolist()
            print("GPU", args.ell, i, item["q"], item["primary"]["ms"], item["full"]["ms"], flush=True)
            (folder / "timing.json").write_text(json.dumps(dict(width=args.width, ell=args.ell, rows=items),
                                                           indent=2, allow_nan=False), encoding="utf8")


def quality(args, folder):
    width, height = args.width, args.width * 9 // 16
    app, graph, gp = setup(width, args.ell)
    items = list(cases(args.ell))

    def readback():
        app.frame()
        image = graph.get_output("GPIS.color").to_numpy().reshape(height, width, 4)
        if not np.isfinite(image).all():
            raise RuntimeError("Nonfinite pixels")
        return image

    # Independent pilot. Hold both masks and all depth thresholds fixed across the sweep.
    configure(gp, items[0], True, 7242811)
    pilot = np.stack([readback()[:, :, 3].copy() for _ in range(64)])
    hit_rate = (pilot >= 0.).mean(axis=0)
    region = hit_rate > 0.
    thin = region & (hit_rate < .2)
    thresholds = np.quantile(pilot[pilot >= 0.], np.arange(1, 10) / 10.)
    if not thin.any() or not (0 < region.mean() < 1):
        raise RuntimeError("Empty cloud or thin-cloud region")
    np.savez(folder / "pilot.npz", hitRate=hit_rate, roi=region, thin=thin, thresholds=thresholds)
    print("ROI", args.ell, int(region.sum()), int(thin.sum()), thresholds, flush=True)
    # Use 16 x 9 image regions to estimate spatial biases without treating single-pixel
    # Monte Carlo noise as a change of appearance.
    tile = width // 16
    def pool(a):
        return a.reshape(9, tile, 16, tile).sum(axis=(1, 3), dtype=np.float64).ravel()

    counts = pool(region)
    def tiles(a):
        return pool(a * region) / np.maximum(1, counts)

    for item in items:
        configure(gp, item, True, 23617500)
        transmission = np.zeros((height, width))
        primary, tile_t = [], []
        for _ in range(args.samples):
            image = readback()
            d = image[:, :, 3]
            miss = d < 0
            transmission += miss
            selected = d[region]
            hit = selected >= 0
            # CDF(d) counts all hits up to d, treating misses as +infinity.
            cdf = np.histogram(selected[hit], bins=np.r_[-np.inf, thresholds, np.inf])[0].cumsum()[:-1] / len(selected)
            primary.append([miss[region].mean(), miss[thin].mean(), np.maximum(0., selected).mean(dtype=np.float64),
                            (image[:, :, 1][region] ** 2).mean(dtype=np.float64), *cdf])
            tile_t.append(tiles(miss))
        configure(gp, item, False, 44813200)
        rgb = np.zeros((height, width, 3))
        brightness, tile_y = [], []
        for _ in range(args.lit_samples):
            image = readback()[:, :, :3]
            rgb += image
            y = .2126 * image[:, :, 0] + .7152 * image[:, :, 1] + .0722 * image[:, :, 2]
            brightness.append(y[region].mean(dtype=np.float64))
            tile_y.append(tiles(y))
        if np.mean(brightness) <= 0 or np.var(brightness) == 0.:
            raise RuntimeError("Empty or repeated samples")
        np.savez(folder / f"q{item['q']:.6g}.npz", primary=primary, brightness=brightness,
                 rgb=rgb / args.lit_samples, transmission=transmission / args.samples,
                 counts=counts, tileT=tile_t, tileY=tile_y, **item)
        print("QUALITY", args.ell, item["q"], np.mean(primary, axis=0)[:2], np.mean(brightness), flush=True)

    # Counters are deliberately disabled in timing and quality renders.
    graph.mark_output("GPIS.traversalStats")
    for item in items:
        for stage in ("primary", "full"):
            configure(gp, item, stage == "primary", 20261024)
            totals = []
            for _ in range(8):
                app.frame()
                data = graph.get_output("GPIS.traversalStats").to_numpy().reshape(-1, 4)
                totals.append(data.mean(axis=0, dtype=np.float64))
            item[stage] = dict(zip(("visits", "profiles", "skip2", "skip4"), np.mean(totals, axis=0).tolist()))
    (folder / "counters.json").write_text(json.dumps(items, indent=2, allow_nan=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timing", "quality"))
    parser.add_argument("--ell", type=float, required=True, choices=(.052, .0065))
    parser.add_argument("--width", type=int, help="Default 512 for timing or 192 for quality, aspect ratio 16:9")
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--lit-samples", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ASSETS / "spacing")
    args = parser.parse_args()
    if args.width is None:
        args.width = 512 if args.mode == "timing" else 192
    if args.width < 16 or args.width % 16 or min(args.frames, args.rounds) < 1 or min(args.samples, args.lit_samples) < 2:
        parser.error("Use a width divisible by 16 and positive timing counts.")
    folder = args.output / f"ell{args.ell:g}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.mode == "timing":
        timing(args, folder)
    else:
        quality(args, folder)


if __name__ == "__main__":
    main()
