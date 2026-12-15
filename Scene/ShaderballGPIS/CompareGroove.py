"""Compare Falcor's two 512-square Shaderball captures on the projected upper groove.

The groove is the intersection of the inner sphere with the cavity cutter
in Bake.py. This is an image-space measurement, including occluded parts
of the projected curve, not a mask of GPU hit points or a ground truth.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2] / "build/GPIS-Talk/Shaderball-Falcor"
SIZE, SPP = 512, 1024
MODES = ("macrofacet", "lattice")
WIDTHS = (8, 12, 16, 20)
DEFAULT_WIDTH = 16


def unit(x):
    return x / np.linalg.norm(x)


def project_groove(samples=7200):
    # Coordinates in Bake.shaderball() are shifted and divided by 0.8.
    center = np.array([0., .8, 0.])
    delta = np.array([0., .4, .4])
    radius, cutter = .75 * .8, .7 * .8
    axis = unit(delta)
    h = (radius**2 - cutter**2 + delta @ delta) / (2 * np.linalg.norm(delta))
    r = np.sqrt(radius**2 - h**2)
    origin = center + h * axis
    xdir = np.array([1., 0., 0.])
    ydir = np.cross(xdir, axis)
    t = np.linspace(0, 2*np.pi, samples, endpoint=False)[:, None]
    world = origin + r * (xdir * np.cos(t) + ydir * np.sin(t))
    np.testing.assert_allclose(np.linalg.norm(world - center, axis=1), radius)
    np.testing.assert_allclose(np.linalg.norm(world - center - delta, axis=1), cutter)
    eye = np.array([2., 3., 7.])
    forward = unit(np.array([0., .6, 0.]) - eye)
    right = unit(np.cross(forward, [0., 1., 0.]))
    up = np.cross(right, forward)
    v = world - eye
    focal = SIZE / (2*np.tan(np.deg2rad(10.)))
    return SIZE/2 + focal * np.stack([v @ right, -v @ up], axis=1) / (v @ forward)[:, None]


def region_maps():
    curve = project_groove()
    center = (curve.max(axis=0) + curve.min(axis=0)) / 2
    y, x = np.mgrid[:SIZE, :SIZE] + .5
    # Only the bounding box padded by the widest band can be selected.
    lo, hi = curve.min(axis=0) - max(WIDTHS), curve.max(axis=0) + max(WIDTHS)
    box = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
    dist = np.full_like(x, np.inf)
    dist[box] = cKDTree(curve).query(np.stack([x[box], y[box]], axis=1))[0]
    # Split in screen space about the projected ellipse center. Image y points down.
    a = np.arctan2(y - center[1], x - center[0])
    quadrant = np.floor((a + np.pi/4) / (np.pi/2)).astype(int) % 4
    return curve, center, dist, quadrant


def luminance(n):
    folder = ROOT / f"{SIZE}px-{n}spp"
    meta = [json.loads((folder / f"{m}.json").read_text(encoding="utf-8")) for m in MODES]
    for rec, expected in zip(meta, ("MacrofacetGPISPass", "LatticeGPISPass")):
        assert rec["renderPass"] == expected and rec["spp"] == n
        assert rec["resolution"] == [SIZE, SIZE] and rec["properties"]["shaderballReference"]
        assert rec["amplitude"] == .08 and rec["lengthScale"] == .4
    for k in ("sdfFile", "seed", "sdfGroundHalfExtent", "tabulatedOctreeSigma"):
        assert meta[0]["properties"][k] == meta[1]["properties"][k]
    rgb = [np.load(folder / f"{m}.npy") for m in MODES]
    Y = np.stack([image @ np.array([.2126, .7152, .0722]) for image in rgb])
    assert Y.shape == (2, SIZE, SIZE) and np.isfinite(Y).all()
    return Y


def metrics(Y, mask):
    m, l = Y[:, mask]
    return dict(pixels=len(m), macrofacet=float(m.mean()), lattice=float(l.mean()),
                relative_percent=float(100*(l.mean()/m.mean() - 1)),
                mean_absolute_difference=float(np.mean(np.abs(l-m))),
                rms_difference=float(np.sqrt(np.mean((l-m)**2))))


def compare(Y, mask, quadrant):
    values = {name: metrics(Y, mask & (quadrant == i))
              for i, name in enumerate(("right", "bottom", "left", "top"))}
    values["ring"] = metrics(Y, mask)
    values["sides"] = metrics(Y, mask & (quadrant % 2 == 0))
    assert sum(values[name]["pixels"] for name in ("left", "right", "top", "bottom")) == values["ring"]["pixels"]
    values["side_to_top_contrast"] = {key: (values["sides"][key]-values["top"][key]) /
                                      (values["sides"][key]+values["top"][key]) for key in MODES}
    return values


def main():
    curve, center, dist, quadrant = region_maps()
    full = luminance(SPP)
    first = luminance(SPP//2)
    # The captures at 512 and 1024 spp are checkpoints in the same accumulation.
    second = 2*full - first
    results = {w: compare(full, dist <= w, quadrant) for w in WIDTHS}
    halves = [compare(h, dist <= DEFAULT_WIDTH, quadrant) for h in (first, second)]
    header = dict(size=SIZE, spp=SPP, center=center.tolist(), half_width=DEFAULT_WIDTH,
                  curve_bbox=[curve.min(0).tolist(), curve.max(0).tolist()],
                  region="Distance in pixels to projected groove centerline, including occluded arcs.",
                  units="Scene-linear Y. Relative percent = 100*(Lattice/Macrofacet - 1).",
                  contrast="(sides-top)/(sides+top), using region means.",
                  results=results, disjoint_halves=halves)
    path = ROOT / f"{SIZE}px-{SPP}spp" / "groove.json"
    path.write_text(json.dumps(header, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(path)
    for name, entry in results[DEFAULT_WIDTH].items():
        print(name, entry)
    for values in (*results.values(), *halves):
        print("top, right, bottom, left, ring", [round(values[k]["relative_percent"], 2)
                                                  for k in ("top", "right", "bottom", "left", "ring")])


if __name__ == "__main__":
    main()
