"""Capture the paired Dragon ablation in Release Falcor, one path/pixel/frame.

Run ValidateDenoise.py --scene DragonGPIS --width 512 --reference-only
--reference-samples 2048 --output build/TungstenGPIS/statistical-denoise first.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from AnalyzeStatisticalDenoise import DEFAULT, LEVELS, METHODS, masks, report, timings
from DenoiseReport import display, png
from ValidateDenoise import GUIDES, ROOT, SEED, create_pass, read


MODES = dict(B="plain", C="guided", D="stat-depth", E="stat-normal", F="stat-specular")
STATS = ("statDepth0", "statDepth1", "statNormal", "statDiag", "statCross")


def make_graph(app, width, height):
    graph = app.create_render_graph("StatisticalDenoise")
    folder = ROOT / "Scene/DragonGPIS"
    gp = create_pass(graph, folder, folder.name, lattice_mode=2)
    gp.set_properties({"sdfGroundEnabled": True, "tabulatedOctree": True, "tabulatedOctreeSigma": 3.})
    graph.create_pass("A", "AccumulatePass", {"precisionMode": "Single"})
    graph.add_edge("GPIS.color", "A.input")
    graph.mark_output("A.output")
    for key, mode in MODES.items():
        graph.create_pass(key, "GPISDenoisePass", {"mode": mode})
        for channel in GUIDES + (STATS if key in "DEF" else ()):
            graph.add_edge("GPIS." + channel, key + "." + channel)
        graph.mark_output(key + ".output")
        graph.mark_output(key + ".raw")
    for name in ("color", "hitInfo", *STATS):
        graph.mark_output("GPIS." + name)
    app.render_graph = graph
    app.load_scene(folder / "DragonGPIS.pyscene")
    app.scene.camera.aspectRatio = width / height
    return graph, gp


def profile(app, gp, frames):
    """Separate a forced rebuild from steady frames, excluding JIT and readbacks."""
    profiler = app.profiler
    profiler.enabled = True
    profiler.paused = False

    def run(rebuild):
        def step():
            if rebuild:
                gp.set_properties({"seed": SEED})
            app.frame()

        for _ in range(5):
            step()
        profiler.start_capture(frames + 1)
        for _ in range(frames + 1):
            step()
        events = profiler.end_capture()["events"]
        result = {}
        for key in (("StatisticalGuides",) if rebuild else ("GPIS", *METHODS)):
            values = next(v["records"] for k, v in events.items() if k.endswith(f"/{key}/gpu_time"))
            if len(values) != frames or not np.isfinite(values).all() or min(values) <= 0:
                raise RuntimeError(f"Invalid GPU timings for {key}: {values}")
            result[key] = float(np.median(values))
        return result

    steady = run(False)
    build = run(True)["StatisticalGuides"]
    profiler.enabled = False
    print("GPU ms", steady, "guide build", build, flush=True)
    return dict(timing_frames=frames, pass_ms=steady, guide_ms=build,
                gpu_ms={k: steady["GPIS"] + steady[k] for k in METHODS})


def guides(graph, width, height):
    return {k: graph.get_output("GPIS." + k).to_numpy().reshape(height, width, 4).astype(np.float32)
            for k in STATS}


def check_guides(data, folder):
    lo, hi, normal, diag, cross = (data[k] for k in STATS)
    probs = np.concatenate((lo, hi, diag[..., 3:], cross[..., 3:]), axis=2)
    if not all(np.isfinite(x).all() for x in data.values()) or probs.min() < 0 or normal[..., 3].min() < 0:
        raise ValueError("Invalid guide values")
    np.testing.assert_allclose(probs.sum(axis=2), 1., atol=1.e-3)
    hit = (lo + hi).sum(axis=2)
    if not (hit.max() > .9 and hit.min() < .1 and normal[..., 3].max() > 0.):
        raise ValueError("Empty field, background or key response")
    valid = hit > .001
    np.testing.assert_allclose(diag[valid, :3].sum(axis=-1), 1., atol=.002)
    n = normal[valid, :3]
    second = np.zeros((len(n), 3, 3))
    second[:, range(3), range(3)] = diag[valid, :3]
    for i, (j, k) in enumerate(((0, 1), (0, 2), (1, 2))):
        second[:, j, k] = second[:, k, j] = cross[valid, i]
    min_eigenvalue = np.linalg.eigvalsh(second - n[:, :, None]*n[:, None, :]).min()
    if min_eigenvalue < -.002:
        raise ValueError(f"Normal covariance outside FP16 tolerance: {min_eigenvalue}")
    np.savez(folder / "guides.npz", **data)
    png(np.repeat(hit[..., None], 3, 2), folder / "coverage.png")
    png(.5*(normal[..., :3]+1.) * hit[..., None], folder / "normal.png")
    key = normal[..., 3:]
    png(np.repeat(key/(1.+key), 3, 2), folder / "key.png")
    return hit, dict(max_mass_error=float(abs(probs.sum(axis=2)-1.).max()),
                     min_cov_eigenvalue=float(min_eigenvalue), max_log_key=float(key.max()))


def validate(args):
    import falcor as f

    folder = args.root
    ref = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    w, h = ref["width"], ref["height"]
    with np.load(folder / "reference.npz") as fref:
        target = display(fref["reference"].astype(np.float64))
    regions = masks(target)
    app = f.Testbed(width=w, height=h, create_window=False, device=f.Device(type=f.DeviceType.D3D12))
    graph, gp = make_graph(app, w, h)
    meta = dict(scene="DragonGPIS", width=w, height=h, seed=SEED, source="LatticeGPISPass",
                settings={k: gp.properties[k] for k in ref["settings"]})
    if ref["scene"] != meta["scene"] or meta["settings"] != ref["settings"] or h*2 != w:
        raise ValueError("Mismatched Dragon reference")
    app.frame()
    first = guides(graph, w, h)
    estimated, meta["guide_checks"] = check_guides(first, folder)
    print("Guide validation", meta["guide_checks"], flush=True)
    meta.update(profile(app, gp, args.frames))
    counts = timings(meta)[-1]
    checkpoints = sorted(set(LEVELS).union(*(c.values() for c in counts.values())))
    seeds = [SEED + i*max(checkpoints) for i in range(args.repeats)]
    if ref["seed"] < seeds[-1] + max(checkpoints):
        raise ValueError("Reference must use an independent stream after the paired trials")
    meta.update(samples=checkpoints, seeds=seeds)
    hit_sum = np.zeros((h, w))
    means, m2, scores = {}, {}, {}
    old = ROOT / "build/TungstenGPIS/denoise/DragonGPIS/1.npz"
    for trial, seed in enumerate(seeds):
        gp.set_properties({"seed": seed})
        summed = np.zeros_like(target)
        for n in range(1, max(checkpoints)+1):
            app.frame()
            if trial == 0:
                summed += read(graph, "GPIS.color", w, h)
            hit_sum += graph.get_output("GPIS.hitInfo").to_numpy().reshape(h, w, 4)[..., 0]
            if n not in checkpoints:
                continue
            rgb = {k: read(graph, k+".output", w, h) for k in METHODS}
            if trial == 0:
                np.testing.assert_allclose(rgb["A"], summed/n, atol=2.e-6, rtol=1.e-5)
                for k in MODES:
                    np.testing.assert_allclose(read(graph, k+".raw", w, h), rgb["A"], rtol=1.e-5, atol=2.e-6)
                if n == 1 and w == 512 and old.exists():
                    with np.load(old) as prev:
                        meta["legacy_1spp_identical"] = {k: np.array_equal(rgb[k], prev[name])
                                                        for k, name in zip("ABC", ("raw", "plain", "guided"))}
                np.savez(folder / f"{n}.npz", **rgb)
            if n in LEVELS:
                for k, img in rgb.items():
                    name = f"{n}-{k}"
                    mapped = display(img.astype(np.float64))
                    if trial == 0:
                        means[name] = np.zeros_like(mapped)
                        m2[name] = 0.
                        scores[name] = []
                    delta = mapped - means[name]
                    means[name] += delta/(trial+1)
                    m2[name] += float((delta*(mapped-means[name])).mean())
                    se = (mapped-target)**2
                    scores[name].append([-10*np.log10(err.mean()) for err in (se, se[regions["highlight"]], se[regions["edge"]])])
        for k, values in guides(graph, w, h).items():
            np.testing.assert_array_equal(values, first[k], err_msg=f"Guide {k} changed with the noise seed")
        print(f"Validated trial {trial+1}/{args.repeats}, seed {seed}, spp {checkpoints}", flush=True)
    meta["trials"] = {name: dict(psnr=np.mean(s, axis=0).tolist(), std=np.std(s, axis=0, ddof=1).tolist(),
                                 variance=m2[name]/(args.repeats-1), per_seed=s)
                      for name, s in scores.items()}
    coverage = hit_sum / (args.repeats*max(checkpoints))
    png(np.repeat(coverage[..., None], 3, 2), folder / "observed.png")
    meta["guide_checks"].update(coverage_mae=float(abs(estimated-coverage).mean()),
                                mean_coverage=float(estimated.mean()), sample_coverage=float(coverage.mean()))
    (folder / "low.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    report(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if min(args.repeats, args.frames) < 2:
        parser.error("Expected at least two frames and two independent sample streams")
    validate(args)
