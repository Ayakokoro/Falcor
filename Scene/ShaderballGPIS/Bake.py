"""Bake the shared Falcor Shaderball field for LatticeGPISPass and MacrofacetGPISPass.

Run from the repository root with python -B Scene/ShaderballGPIS/Bake.py.
The 609³ nodes include four padding cells outside each face of the 3-unit
process box. Only the mean varies. Sigma and ell broadcast across the grid.
"""
from pathlib import Path
import struct

import numpy as np


OUTPUT = Path(__file__).resolve().parents[2] / "build/GPIS-Talk/Shaderball-Falcor/Shaderball.gpis"
N, STEP, SLAB = 609, .005, 8
ORIGIN = (-1.52, -.519, -1.52)
SIGMA, ELL = .08, .4


# Knob geometry from Source/RenderPasses/LatticeGPIS/BakeShaderball.cs.slang.
# Copyright 2020 Towaki Takikawa. Copyright (c) 2021, NVIDIA CORPORATION.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def smooth_union(a, b, width):
    h = np.clip(.5 + .5 * (b - a) / width, 0., 1.)
    return b + (a - b) * h - width * h * (1. - h)


def shaderball(x, y, z):
    x, y, z = x / .8, (y - .8) / .8, z / .8
    r = np.sqrt(x*x + y*y + z*z)
    outer = r - 1.
    cut = np.sqrt(x*x + (y - .5)**2 + (z - .5)**2) - .7
    ty = .70710678 * ((y - .2) + (z - .2))
    tz = .70710678 * ((z - .2) - (y - .2))
    etch = np.sqrt((np.sqrt(x*x + tz*tz) - 1.)**2 + ty*ty) - .05
    shell = -smooth_union(cut, -outer, .1)
    ball = np.maximum(-etch, np.minimum(shell, r - .75))

    by = y + .775
    radial = np.sqrt(x*x + z*z)

    def cylinder(radius, half_height):
        a, b = radial - radius, np.abs(by) - half_height
        return np.minimum(np.maximum(a, b), 0.) + np.sqrt(np.maximum(a, 0.)**2 + np.maximum(b, 0.)**2)

    base = smooth_union((radial + (-by - .9)) * (np.pi / 3.), (radial + (by - .9)) * (np.pi / 3.), .02)
    base = np.maximum(base, cylinder(1.1, .25)) * .7
    base = np.maximum(-cylinder(.6, .3), base)
    prism = np.maximum(np.abs(by) - .3, np.maximum(np.abs(x) * .866025 + (1. - z) * .5, -(1. - z)) - .6)
    base = np.maximum(-prism, base)
    return .8 * np.minimum(-smooth_union(outer, -base, .1), ball)


def write_slab(stream, values):
    # Same Blosc memcpy frame as Scene/TungstenGPIS/TestMacrofacet.py.
    n = values.nbytes
    stream.write(struct.pack("<I4B3I", n + 16, 2, 1, 2, values.itemsize, n, n, n + 16))
    stream.write(values.tobytes(order="C"))


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".gpis.tmp")
    with tmp.open("wb") as stream:
        # GPS1, one object, ground at y=0. Uniform green mirror material.
        stream.write(struct.pack("<IIf9I11fI", 0x31535047, 1, 0., N, N, N, 1, 1, 1, 1, 1, 1,
                                 *ORIGIN, STEP, ELL, ELL, .15, .8, .5, 0., 1., 0))
        offsets = np.arange(N, dtype=np.float32) * STEP
        x = (ORIGIN[0] + offsets)[None, None, :]
        y = (ORIGIN[1] + offsets)[None, :, None]
        low, high = np.inf, -np.inf
        for first in range(0, N, SLAB):
            z = (ORIGIN[2] + offsets[first:first+SLAB])[:, None, None]
            values = shaderball(x, y, z).astype("<f2")
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid mean at slab {first}")
            low, high = min(low, float(values.min())), max(high, float(values.max()))
            write_slab(stream, values)
        write_slab(stream, np.array([SIGMA], dtype="<f4"))
        write_slab(stream, np.array([ELL], dtype="<f4"))
    tmp.replace(OUTPUT)
    print(f"{OUTPUT} ({N}^3, range [{low}, {high}], sigma={SIGMA}, ell={ELL})")


if __name__ == "__main__":
    main()
