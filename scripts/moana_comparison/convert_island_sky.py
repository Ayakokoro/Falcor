"""Bake Moana's PBRT-v4 skydome into a world-aligned Falcor lat-long EXR.

Requires numpy, Pillow and OpenEXR. Leave the Falcor EnvMap rotation at zero.
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image


DEFAULT_OUTPUT = (Path(__file__).resolve().parents[2] / "captures/moana-native-lighting"
                  / "islandsunVIS-falcor-world.exr")


def read_sky(directory):
    text = (directory / "island.pbrt").read_text(encoding="utf-8")
    # Support this skydome only. A different transform or light scale needs a new conversion.
    block = re.search(
        r'AttributeBegin\s+Scale\s+-1\s+1\s+1\s+Rotate\s+90\s+-1\s+0\s+0\s+'
        r'Rotate\s+([-+.\d]+)\s+0\s+0\s+1\s+LightSource\s+"infinite"\s+'
        r'"string filename"\s*\[\s*"([^"]+)"\s*\]\s*AttributeEnd',
        text.split("WorldBegin", 1)[-1],
    )
    if not block:
        raise ValueError("Expected the Moana island.pbrt skydome transform and infinite light")
    with Image.open(directory / block[2]) as image:
        if image.width != image.height or image.mode != "RGB":
            raise ValueError("Expected square RGB8 equal-area PNG")
        return np.asarray(image), np.deg2rad(float(block[1]))


def convert(pixels, rotation, width):
    """Integrate 2x2 PBRT nearest samples per Falcor texel, in linear RGB."""
    height = width // 2
    size = pixels.shape[0]
    rgb = np.empty((height, width, 3), dtype=np.float16)
    srgb = np.arange(256, dtype=np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    # Falcor latlong_map_to_world = (sin(theta) sin(phi), cos(theta), -sin(theta) cos(phi)).
    # Inverse of PBRT's S(-1,1,1) Rx(-90) Rz(rotation) gives light azimuth
    # phi + pi/2 - rotation and polar angle theta. The top row looks along world +Y.
    phi = np.pi * ((np.arange(2 * width) + 0.5) / width - 1)
    azimuth = phi + np.pi / 2 - rotation
    x, y = np.cos(azimuth), np.sin(azimuth)
    fraction = np.arctan2(np.abs(y), np.abs(x)) * (2 / np.pi)

    for row in range(0, height, 32):
        end = min(row + 32, height)
        theta = np.pi * (np.arange(2 * row, 2 * end)[:, None] + 0.5) / (2 * height)
        z = np.cos(theta)
        # PBRT EqualAreaSphereToSquare folds the southern hemisphere toward the corners.
        r = np.sqrt(1 - np.abs(z))
        v = fraction * r
        u = r - v
        u, v = np.where(z < 0, 1 - v, u), np.where(z < 0, 1 - u, v)
        ix = ((1 + np.copysign(u, x)) * (size / 2)).astype(np.int32)
        iy = ((1 + np.copysign(v, y)) * (size / 2)).astype(np.int32)
        # At some output widths a ray falls exactly on an octahedral seam.
        # Match PBRT's WrapMode::OctahedralSphere at u or v == 1.
        for axis, other in ((ix, iy), (iy, ix)):
            seam = axis == size
            if seam.any():
                axis[seam] = size - 1
                other[seam] = size - 1 - other[seam]
        samples = linear[pixels[iy, ix]]
        rgb[row:end] = samples.reshape(end - row, 2, width, 2, 3).mean(axis=(1, 3))
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbrt", type=Path, default=os.getenv("MOANA_PBRT", "E:/syc/island/island/pbrt-v4"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=8192)
    args = parser.parse_args()
    if args.width < 2 or args.width % 2:
        parser.error("--width must be positive and even")
    pixels, rotation = read_sky(args.pbrt)
    rgb = convert(pixels, rotation, args.width)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION}, {"RGB": rgb}).write(str(args.output))
    print(f"{args.output} ({args.width} x {args.width // 2}, linear RGB half)")


if __name__ == "__main__":
    main()
