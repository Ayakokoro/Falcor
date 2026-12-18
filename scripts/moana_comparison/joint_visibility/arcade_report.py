"""Measure the direct-light Arcade experiment. Run without arguments to use
all complete render folders, or specify 256 and/or 512 explicitly.

& "$HOME/AppData/Local/Python/pythoncore-3.14-64/python.exe" -B -X utf8 scripts/moana_comparison/joint_visibility/arcade_report.py
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

import transfer_report as tr

ROOT = tr.CAPTURES / "arcade-joint"
CASES = {256: "arcade-256", 512: "arcade-di"}
MODES = ("exp", "raw", "mask", "off")


def reference(n, out):
    case = CASES[n]
    src = tr.TREES / case / "project"
    control = tr.read_json(src / "control.json")
    ref = control["passes"]["ref"]
    config = tr.read_json(tr.CAPTURES.parent / "build/voxel-area-comparison" / case / "cfg.json")
    metrics = control["metrics"]
    assert metrics["spp"] == config["spp"] == 1024 and metrics["mode"] == "DI"
    assert metrics["resolution"] == config["n"] == n and metrics["scene"] == "Arcade"
    assert config["params"]["maxBounce"] == ref["pass_properties"]["maxSurfaceBounces"] == 0
    assert config["camera"] == ref["camera"] and ref["light_count"] == 1 and not ref["useEnv"]
    np.testing.assert_allclose(ref["intensity"], [np.pi]*3, rtol=1e-6)
    np.testing.assert_allclose(ref["direction"], config["angles"]["project"], atol=1e-6)
    image = tr.exr(src/"ref.exr")[0]
    assert image.shape == (n, n, 3) and np.isfinite(image).all()
    b = io.BytesIO()
    np.save(b, image)
    assert hashlib.sha256(b.getvalue()).hexdigest() == ref["hash"]
    # Original 256 coverage file has expired. The aligned white-background
    # Lambert reference reproduces both coverage count and foreground mean.
    coverage = Path(control["coverage"])
    white = tr.CAPTURES / "di-comparison/Arcade" / str(n) / "poster-flat"
    white = (white if n == 256 else white / "DI") / "falcor-mesh-lambert.exr"
    recovered = (tr.exr(white)[0] != 1).any(axis=-1)
    if coverage.is_file():
        subject = np.load(coverage, allow_pickle=False).squeeze() > 0
        np.testing.assert_array_equal(subject, recovered)
    else:
        coverage, subject = white, recovered
    assert subject.shape == (n, n) and int(subject.sum()) == metrics["coverage_pixels"]
    np.testing.assert_allclose((image[subject] @ tr.LUMA).mean(), metrics["mean_y_pt"], rtol=1e-10)
    return image.astype(float), subject, dict(samples=1024, camera=ref["camera"],
        direction=ref["direction"], coverage=tr.provenance(coverage, out),
        reference=tr.provenance(src/"ref.exr", out))


def compare(n, root, out):
    folder = out / str(n)
    folder.mkdir(parents=True, exist_ok=True)
    ref, subject, info = reference(n, out)
    images = {"ref": ref}
    bake = root / str(n) / "bake/verified.json"
    if bake.exists():
        info["bake"] = tr.read_json(bake)
    fit = root / str(n) / "fit/stats.json"
    if fit.exists():
        info["fit"] = tr.read_json(fit)
    sweep = root / str(n) / "sweep/results.json"
    if sweep.exists():
        info["sweep"] = tr.read_json(sweep)
    renders = info["renders"] = {}
    for mode in MODES:
        f = root / str(n) / "render" / f"project-{mode}.npy"
        a = np.load(f, allow_pickle=False)
        assert a.shape == ref.shape and np.isfinite(a).all(), f
        images[mode] = a.astype(float)
        meta = f.with_suffix(".json")
        record = tr.read_json(meta) if meta.exists() else {}
        if record:
            assert record["samples"] == info["samples"] and record["resolution"] == n
            assert record["camera"] == info["camera"] and record["mode"] == mode
            assert record["lambertDiffuse"] and record["jointLight"] == 1
            assert (record["internalVisibilityMode"], record["jointMode"]) == {
                "off": (2, 0), "mask": (1, 0), "exp": (2, 2), "raw": (2, 1)}[mode]
            np.testing.assert_allclose(record["direction"], info["direction"], atol=1e-6)
            np.testing.assert_allclose(record["intensity"], [np.pi]*3, atol=1e-6)
        renders[mode] = dict(**tr.provenance(f, out), capture=record)
    assert len({r["capture"].get("seed") for r in renders.values()}) == 1
    # Record the control replay differences but don't assume CPU vs old GPU
    # baking gives bit-identical voxels.
    for key in ("off", "mask"):
        prev = tr.exr(tr.TREES / CASES[n] / "project" / (key+".exr"))[0]
        renders[key]["old_rgb_rmse"] = float(np.sqrt(np.mean((prev-images[key])**2)))
    info["pictures"] = {}
    for mode, a in images.items():
        p = folder / (mode+".png")
        Image.fromarray(tr.aces(a)).save(p)
        info["pictures"][mode] = tr.export_preview(p)
    Image.fromarray(subject.astype("u1")*255).save(folder/"subject.png")
    # |Y_exp - Y_raw| is independent of Mesh PT. The peak selects a crop for
    # inspection, never the subject ROI for aggregate accuracy.
    delta = (images["exp"]-images["raw"]) @ tr.LUMA
    error = np.abs(delta)
    peak_y, peak_x = map(int, np.unravel_index(error.argmax(), error.shape))
    size = n//8
    x, y = [min(n-size, max(0, k-size//2)) for k in (peak_x, peak_y)]
    info.update(peak=[peak_x, peak_y], crop=[x, y, size], size=n)
    crop = np.zeros_like(subject)
    crop[y:y+size, x:x+size] = True
    masks = {"subject": subject, "full": np.ones_like(subject), "peak_crop": crop}
    a = np.sqrt(np.minimum(1, error/.01))[..., None]
    color = np.where(delta[..., None] >= 0, [255, 154, 46], [57, 200, 255])
    heat = np.rint([12, 24, 37]*(1-a)+color*a).astype("u1")
    Image.fromarray(heat).save(folder/"delta.png")
    info["pictures"]["delta"] = tr.export_preview(folder/"delta.png")
    # Run the same CLI for both comparisons. Use full resolution context
    # before pooling the unquantized FLIP map over each region.
    rows = info["metrics"] = []
    for target, keys in (("ref", MODES), ("raw", ("exp",))):
        job = folder if target == "ref" else folder/"vs-raw"
        if target == "raw":
            job.mkdir(exist_ok=True)
            for key in ("ref", "exp"):
                src = "raw.png" if key == "ref" else "exp.png"
                (job/(key+".png")).write_bytes((folder/src).read_bytes())
        for mode, flip, _, _ in tr.flip_maps(job, keys, (n, n)):
            for region, m in masks.items():
                scores = tr.measure(images[mode], images[target], m, flip)
                signed = (images[mode][m] - images[target][m]) @ tr.LUMA
                abs_y = abs(signed)
                p99, p999, peak = np.quantile(abs_y, [.99, .999, 1])
                rows.append(dict(size=n, region=region, target=target, mode=mode,
                    pixels=int(m.sum()), y_reference=float((images[target][m] @ tr.LUMA).mean()),
                    y=scores["y"], bias_pct=scores["diff_pct"], y_mae=scores["mae"],
                    rgb_mae=scores["rgb_mae"], flip=scores["flip"],
                    y_rmse=float(np.sqrt(np.mean(signed**2))), y_mean_delta=float(signed.mean()),
                    p99=p99, p999=p999, max_abs_y=peak, over_001=int((abs_y > .001).sum()),
                    over_01=int((abs_y > .01).sum()), over_001_pct=100*float((abs_y > .001).mean()),
                    over_01_pct=100*float((abs_y > .01).mean())))
                if region == "subject":
                    print(n, mode, "vs", target, "MAE %.8f P99 %.8f Max %.7f FLIP %.7f >0.01 %d" %
                          (scores["mae"], p99, peak, scores["flip"], rows[-1]["over_01"]))
    return info


def build(sizes, root=ROOT):
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    report = {n: compare(n, root, out) for n in sizes}
    template = Path(__file__).with_name("arcade_view.html").read_text(encoding="utf-8")
    page = template.replace("__DATA__", json.dumps(report, allow_nan=False, separators=(",", ":")).replace("</", "<\\/"))
    (out / "compare.html").write_text(page, encoding="utf-8")
    rows = [row for item in report.values() for row in item["metrics"]]
    with (out/"metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for item in report.values():
        del item["pictures"]
    (out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out/"compare.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", type=int, nargs="*")
    args = parser.parse_args()
    available = args.sizes or [n for n in CASES if all(
        (ROOT/str(n)/"render"/f"project-{m}.npy").is_file() for m in MODES)]
    if not available or any(n not in CASES for n in available):
        parser.error("Specify 256, 512, or both after rendering the Arcade variants")
    build(available)
