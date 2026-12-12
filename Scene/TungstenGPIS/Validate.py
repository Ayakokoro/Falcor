"""Smoke-test the four baked assets on the active Falcor D3D12 build."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

import numpy as np
from Bake import ROOT, OBJECTS


def check(scene, width, samples):
    folder = ROOT / "Scene" / scene
    cmd = [sys.executable, "-B", str(folder / "RenderGPIS.py"), "--width", str(width), "--samples", str(samples)]
    target = ROOT / "build/TungstenGPIS" / (scene + "-primary.png")
    subprocess.run(cmd + ["--primary", "--output", str(target)], check=True)
    img = np.load(target.with_suffix(".npy"))
    assert img.ndim == 3 and img.shape[2] == 4 and np.isfinite(img).all()
    alpha = img[..., 3]
    assert 0 <= alpha.min() < alpha.max() <= 1.00001
    assert .005 < alpha.mean() < .9 and img[:, :, :3].max() > 0
    info = dict(coverage=float(alpha.mean()), width=width, height=img.shape[0], samples=samples)
    # Means of fully covered pixels are independent of the empty background.
    if scene == "ChessSet":
        full = alpha >= .99
        red = img[:, :, 0][full]
        assert np.any(np.abs(red - .222793) < .002) and np.any(np.abs(red - .742643) < .002)
    if scene == "Statue":
        left, right = np.array_split(alpha, 2, axis=1)
        assert min(left.mean(), right.mean()) > .03
        info.update(left=float(left.mean()), right=float(right.mean()))
    if scene == "CoffeeMug":
        # The upper third is above the rim.
        info["steam"] = float(alpha[:img.shape[0]//3].mean())
        assert info["steam"] > 0
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    results = {name: check(name, args.width, args.samples) for name in OBJECTS}
    report = json.dumps(results, indent=2)
    (ROOT / "build/TungstenGPIS/validation.json").write_text(report, encoding="utf-8")
    print(report)

