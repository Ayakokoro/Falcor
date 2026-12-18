"""Fit the flat, direction-dependent albedo control for LenticularWeave."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix

from Generate import HERE, WIDTH, HEIGHT, YARN_SLOPE, atlas, display, linear, write_png
from Reference import project
from Report import mask
from RenderGPIS import DISTANCE, SPAN
from Validate import mean_plane

TRAIN = (-60, -30, -15, 15, 30, 60)
LEVELS = (201, 101, 51)


def axis_projection(source, target):
    """Project fine texels onto a uniform linear basis including both endpoints."""
    t = np.linspace(0., target-1., source)
    lo = np.minimum(t.astype(int), target-2)
    f = t-lo
    basis = csr_matrix((np.column_stack((1.-f, f)).ravel(),
                        (np.arange(source).repeat(2), np.column_stack((lo, lo+1)).ravel())),
                       shape=(source, target))
    return np.linalg.solve((basis.T @ basis).toarray(), basis.T.toarray())


def prints(texture, n):
    """The same number of XZ nodes as the corresponding Joint grid. Never filter across the seam."""
    height = int(np.ceil(HEIGHT*(n-1)/WIDTH)) + 1
    px = axis_projection(texture.shape[1]//2, n)
    pz = axis_projection(texture.shape[0], height)
    panels = []
    for image in np.split(texture, 2, axis=1):
        rgb = image.transpose(2, 0, 1)
        coarse = (pz @ rgb @ px.T).transpose(1, 2, 0)
        panels.append(display(coarse))
    return np.concatenate(panels, axis=1)


def view_x(width, height, angle, along=False):
    """Outgoing unit vectors at pixel centres for the pinhole camera in RenderGPIS.view."""
    v, u = np.mgrid[:height, :width]
    x = (u+.5-width*.5)*SPAN/height/DISTANCE
    z = (v+.5-height*.5)*SPAN/height/DISTANCE
    a = np.radians(angle)
    return (-x if along else np.sin(a) - x*np.cos(a))/np.sqrt(1.+x*x+z*z)


def fit(observations):
    """One scalar for all pixels, views, channels and texture levels. Each view has equal weight."""
    def loss(beta):
        values = []
        for vx, a, b, target in observations:
            p = .5 + .5*np.tanh(beta*vx[:, None])
            values.append(np.mean(np.square(a + p*(b-a) - target)))
        return float(np.mean(values))

    result = minimize_scalar(loss, bounds=(0., 16.), method="bounded", options=dict(xatol=1.e-8))
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError("Flat directional fit did not converge")
    return dict(beta=float(result.x), train_mse=float(result.fun), mean_mse=loss(0.))


def bake(output):
    args = SimpleNamespace(width=224, height=140, yarn_slope=YARN_SLOPE)
    pixels = atlas()
    texture = linear(pixels)
    observations = []
    for angle in TRAIN:
        # Use only training views of the original deterministic profile. No GPIS render
        # or test image is used to estimate either the prints or their mixing function.
        ref = project(args, angle, False, texture, DISTANCE, SPAN, order=2, vertical=8)
        flat, a, b = mean_plane(args, angle, False, texture, rate=8)
        roi = mask(flat[..., 3])
        if not roi.any() or np.min(ref[roi, 3]) < .99:
            raise RuntimeError(f"Invalid interior for view {angle}")
        vx = view_x(args.width, args.height, angle)
        observations.append((vx[roi], a[roi], b[roi], ref[roi, :3]/ref[roi, 3:4]))
        print("training", angle, int(roi.sum()), flush=True)
    params = fit(observations)
    params.update(angles=list(TRAIN), width=args.width, height=args.height, yarn_slope=YARN_SLOPE)
    output.mkdir(parents=True, exist_ok=True)
    for n in LEVELS:
        write_png(output / f"Flat-{n}.png", prints(texture, n))
    if output.resolve() != HERE or not (HERE / "Albedo.png").is_file():
        write_png(output / "Albedo.png", pixels)
    (output / "FlatFit.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf8")
    print(json.dumps(params), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    bake(parser.parse_args().output)
