"""Small controlled GPIS fields shared by both Falcor passes. Run from the repository root."""
from pathlib import Path
import struct
import os
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build" / "CorrelatedLayers"
SEED = 21074351
GAP = (.03125, .0625, .125, .25, .5, 1., 2., 4.)
BASE = (0., .5, 1., 1.5)
COUNT = 16
HEIGHT = 8.
RATIOS = (1., 2., 4., 8., 16.)
WIDTH = (0.25, 1., 3.)
SUB = 32
RENDER_METHODS = ("lattice","fast","precise","two","macro","macro-delta")


def falcor():
    folder = ROOT / "build/windows-vs2022/bin/Release"
    if (folder / "python/falcor").is_dir():
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
        sys.path.insert(0, str(folder / "python"))
    import falcor as f
    return f


def field(path, mean, sigma, ell, step, origin, color=(1., 1., 1.)):
    """Write GPS1, with channels indexed in ZYX order, mean in binary16."""
    channels = [np.asarray(a, dtype=d).reshape((1, 1, 1) if np.ndim(a) == 0 else np.shape(a))
                for a, d in zip((mean, sigma, ell), ("<f2", "<f4", "<f4"))]
    if any(a.ndim != 3 or not np.isfinite(a).all() for a in channels):
        raise ValueError("Channels must be finite 3D arrays or scalars.")
    for a in channels[1:]:
        if any(n not in (1, m) for n, m in zip(a.shape, channels[0].shape)):
            raise ValueError("Incompatible grid shapes")
    if not np.isfinite(step) or step <= 0 or channels[1].min() <= 0 or channels[2].min() <= 0 or min(channels[0].shape) < 2:
        raise ValueError("Invalid field or grid spacing")
    sizes = [v for a in channels for v in a.shape[::-1]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<IIf9I11fI", 0x31535047, 1, 0., *sizes, *origin, step,
                                 channels[2].min(), channels[2].max(), *color, .45, 0., 0))
        for a in channels:
            for start in range(0, len(a), 8):
                slab = a[start:start+8]
                n = slab.nbytes
                stream.write(struct.pack("<I4B3I", n+16, 2, 1, 2, a.itemsize, n, n, n+16))
                stream.write(slab.tobytes(order="C"))
    return path


def axial(tag, z, ell, step=1.):
    # Nodes in the mathematical description run in order along the ray.
    # The object extends from z=0 towards -Z. No scene or flight reset inside.
    values = np.asarray(z)[::-1, None, None]
    if np.ndim(ell):
        ell = np.asarray(ell)[::-1, None, None]
    return field(OUT / "fields" / (tag + ".gpis"), np.broadcast_to(values, (len(z), 3, 3)),
                 1., ell, step, (-step, -step, -step * (len(z)-1)))


def layers(a, q):
    return axial(f"stack-{a:g}-{q:g}", [HEIGHT, a] * COUNT + [HEIGHT], 2. / q)


def ramp(length, ratio, n=SUB):
    # Unit sigma, zero mean plateau in [0, length]. Constant width on both steep edges.
    z = np.r_[HEIGHT, np.zeros(n+1), HEIGHT]
    ell = np.r_[1., np.linspace(1., ratio, n+1), ratio]
    return axial(f"scale-{length:g}-{ratio:g}-{n}", z, ell, length / n)


def renderer(app, f, path, method, settings, name="GPIS", accumulate=False):
    if method not in (*RENDER_METHODS,"fine"):
        raise ValueError(f"Unknown GPIS method {method}")
    graph = app.create_render_graph("CorrelatedLayers")
    data = dict(sdfFile=str(path.resolve(strict=True)), seed=SEED,
                useRussianRoulette=True, russianRouletteStartBounce=3,
                sdfSunEnabled=True, sdfSunSkyScale=0., tabulatedOctree=False)
    if method.startswith("macro"):
        plugin = "MacrofacetGPISPass"
        data.update(phase="lambert", tracking="delta" if method == "macro-delta" else "integral")
    else:
        plugin = "LatticeGPISPass"
        data.update(sdfBSDF="lambert", latticeSpacingInEll=.5, kernelRadiusInEll=3.,
                    latticeMode=2 if method == "two" else 0, latticePairCapacity=16)
        if method=="fast":
            data.update(latticeKnotSubdivisions=1)
        if method=="precise":
            data.update(latticeKnotSubdivisions=2)
    data.update(settings)
    gp = graph.create_pass(name, plugin, data)
    if accumulate:
        graph.create_pass("Mean", "AccumulatePass", {"precisionMode": "Single"})
        graph.add_edge(name + ".color", "Mean.input")
        graph.mark_output("Mean.output")
    else:
        graph.mark_output(name + ".color")
    app.render_graph = graph
    return graph, gp
