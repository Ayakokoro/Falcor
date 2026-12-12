"""Build a portable visual comparison from the linear RGB arrays saved by ValidateDenoise.py."""
import argparse
import base64
import csv
import json
import math
from pathlib import Path
import struct
import zlib

import numpy as np

from ValidateDenoise import CHECKPOINTS, CLOUD_SCENES, OUT

SCENES = ("DragonGPIS", "ChessSet", *CLOUD_SCENES)
METHODS = ("raw", "plain", "guided")


def png(pixels, path=None):
    """Encode a floating RGB visualization, keeping the original data untouched."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w = pixels.shape[:2]
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    rgb = np.rint(255 * np.clip(pixels, 0, 1)).astype(np.uint8)
    scanlines = b"".join(b"\0" + row.tobytes() for row in rgb)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")
    if path is not None:
        path.write_bytes(data)
    return base64.b64encode(data).decode("ascii")


def display(rgb):
    x = np.maximum(0., rgb)
    return (x / (1 + x)) ** (1 / 2.2)


def read_rgb(arrays, key, shape):
    x = arrays[key].astype(np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite {shape} RGB values in {key}, got {x.shape}")
    return x


def measure(delta, abs_display_error):
    mse = float(np.mean(abs_display_error**2))
    r, g, b = delta.mean(axis=(0, 1)).tolist()
    return dict(tm_psnr_db=-10 * math.log10(mse) if mse else "inf",
                tm_mae=float(abs_display_error.mean()), hdr_rmse=math.sqrt(float(np.mean(delta**2))),
                bias_r=r, bias_g=g, bias_b=b, bias_rgb_mean=(r + g + b) / 3)


def collect(folder):
    low, ref = [json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) for name in ("low", "reference")]
    if low["scene"] != folder.name or any(low[k] != ref[k] for k in ("scene", "width", "height", "settings")):
        raise ValueError(f"Low and high spp settings disagree in {folder}")
    if (tuple(low["samples"]) != CHECKPOINTS or ref["samples"] <= max(CHECKPOINTS)
            or max(low["seed"], ref["seed"]) < min(low["seed"] + max(CHECKPOINTS), ref["seed"] + ref["samples"])):
        raise ValueError(f"Expected matched low-spp checkpoints and a disjoint high-spp stream in {folder}")
    w, h = low["width"], low["height"]
    shape = (h, w, 3)
    with np.load(folder / "reference.npz") as arrays:
        reference = read_rgb(arrays, "reference", shape)
    target = display(reference)
    timing = low.get("gpu_ms", {})
    result = dict(width=w, height=h, samples=ref["samples"], source=ref["source"],
                  gpu=timing, frames=low.get("timing_frames"),
                  reference=png(target, folder / "reference.png"), cases={})
    if folder.name in CLOUD_SCENES:
        # Keep the same window as the Sunrise density and correlation-length tests.
        x0, y0, x1, y1 = result["bank"] = [round(135*w/512), round(190*h/288),
                                          round(382*w/512), round(268*h/288)]
    for spp in CHECKPOINTS:
        cases = result["cases"][spp] = {}
        with np.load(folder / f"{spp}.npz") as arrays:
            for method in METHODS:
                rgb = read_rgb(arrays, method, shape)
                mapped = display(rgb)
                error = np.abs(mapped - target)
                row = dict(scene=folder.name, width=w, height=h, spp=spp, reference_spp=ref["samples"],
                           method=method, **measure(rgb - reference, error),
                           seed=low["seed"], reference_seed=ref["seed"],
                           gpis_ms=timing.get("GPIS"), filter_ms=timing.get(method),
                           spacing_in_ell=low["settings"]["latticeSpacingInEll"],
                           cloud_ell=low["settings"].get("cloudCorrelationLength"),
                           bank_tm_psnr_db=None)
                if "bank" in result:
                    roi = np.s_[y0:y1, x0:x1]
                    row["bank_tm_psnr_db"] = measure(rgb[roi] - reference[roi], error[roi])["tm_psnr_db"]
                cases[method] = dict(stats=row, image=png(mapped, folder / f"{spp}-{method}.png"), error=png(4 * error))
    return result


def report(root):
    scenes = {name: collect(root / name) for name in SCENES}
    rows = [entry["stats"] for scene in scenes.values() for case in scene["cases"].values() for entry in case.values()]
    with (root / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(scenes, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (root / "report.html").write_text(template.replace("/*DATA*/", data), encoding="utf-8")
    print(f"{len(rows)} comparisons in {root / 'metrics.csv'}")
    print(root / "report.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT, help="Parent directory of the capture folders.")
    report(parser.parse_args().root)
