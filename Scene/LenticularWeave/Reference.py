"""Integrate visible intervals of the extruded mesh for a low-alias reference.

The triangle vertices and print IDs are those used to generate the OBJ.
This path contains no GPIS code. It provides an independent cross-check
of Falcor's GBufferRT, whose subpixel jitter is coherent along a pleat.
"""
import math

import numpy as np

from Generate import HEIGHT, WIDTH, profile


def envelope(u, s):
    """Visible subintervals of projected segments in camera-to-far order."""
    if s >= 0:
        # Seen from the right. A segment is visible only to the left of
        # the entire silhouette of the segments closer to the camera.
        end = np.minimum.accumulate(u[:0:-1])[::-1]
        start = u[:-1]
    else:
        start = np.maximum.accumulate(u[:-1])
        end = u[1:]
    return start, np.maximum(0., end-start)


def project(args, angle, along, texture, distance, span, order=2, vertical=8, *, top_irradiance=None):
    """Gauss integration across each facet and a midpoint rule vertically."""
    h, w = args.height, args.width
    a = math.radians(angle)
    s, c = math.sin(a), math.cos(a)
    f = h*distance/span
    x, y, side = profile(yarn_slope=args.yarn_slope)
    scale = c*distance if along else distance
    # At a fixed row, the along-fold projection is this horizontal
    # projection times c+s*v/f. There are no folds over the silhouette
    # in the along-fold control for this working distance.
    depth = scale-y if along else distance-s*x-c*y
    u = f*(x if along else c*x-s*y)/depth
    if along and not np.all(np.diff(u) > 0):
        raise ValueError("Along-fold view crosses a silhouette")
    start, lengths = envelope(u, 0. if along else s)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    take = np.flatnonzero(lengths > 0)
    # Subdivide long projected facets as needed for the atlas footprint.
    reps = np.maximum(1, np.ceil(lengths[take]/.12).astype(int))
    idx = np.repeat(take, reps)
    q = np.arange(len(idx)) - np.repeat(np.cumsum(reps)-reps, reps)
    widths = lengths[idx]/np.repeat(reps, reps)
    samples = start[idx, None] + widths[:, None]*(q[:, None] + .5*(nodes+1))
    du = (.5*widths[:, None]*weights).ravel()
    us = samples.ravel()
    i = np.repeat(idx, order)
    # Perspective-correct interpolation at the quadrature points.
    t = (us-u[i])/(u[i+1]-u[i])
    t = t*depth[i]/((1.-t)*depth[i+1]+t*depth[i])
    xs = x[i] + t*(x[i+1]-x[i])
    ys = y[i] + t*(y[i+1]-y[i])
    zs = depth[i] + t*(depth[i+1]-depth[i])
    bside = side[i]
    th, tw = texture.shape[:2]
    tx = (xs/WIDTH+.5)*(tw//2-1) + bside*(tw//2)
    x0 = tx.astype(np.int32)
    fx = tx-x0
    # Linear lookup on the X axis is constant down each extruded strip.
    row_texture = ((1-fx)[:, None, None]*texture[:, x0].transpose(1, 0, 2)
                   + fx[:, None, None]*texture[:, x0+1].transpose(1, 0, 2)).astype(np.float32)
    if top_irradiance is not None:
        # The extruded front is a single-valued height field. Every visible
        # point has an unobstructed vertical light ray. Apply the Lambert
        # cosine of the actual triangle before integrating over the pixel.
        slope = np.diff(y) / np.diff(x)
        gain = top_irradiance / (np.pi * np.hypot(1., slope[i]))
        row_texture *= gain[:, None, None]
    output = np.zeros((h, w, 5), dtype=np.float64)
    for k in range(0, h*vertical, 32):
        pv = (np.arange(k, min(k+32, h*vertical))+.5)/vertical-h*.5
        if along:
            factor = c + s*pv[:, None]/f
            z = (pv[:, None]/f*(distance-c*ys) + s*ys)/factor
            projected = us*factor + .5*(w-1)
            jac = du*factor
        else:
            z = pv[:, None]/f*zs
            projected = np.broadcast_to(us + .5*(w-1), z.shape)
            jac = np.broadcast_to(du, z.shape)
        row, col = np.nonzero(np.abs(z) <= HEIGHT*.5)
        if len(row) == 0:
            continue
        ty = (z[row, col]/HEIGHT+.5)*(th-1)
        y0 = ty.astype(np.int32)
        fy = (ty-y0)[:, None]
        rgb = (1-fy)*row_texture[col, y0] + fy*row_texture[col, np.minimum(th-1, y0+1)]
        pu, pv = projected[row, col], pv[row]+.5*(h-1)
        mass = jac[row, col]/vertical
        u0, v0 = np.floor(pu).astype(int), np.floor(pv).astype(int)
        if u0.min() < 0 or u0.max() >= w-1 or v0.min() < 0 or v0.max() >= h-1:
            raise ValueError("Insufficient sensor margins")
        # Accumulate only the 4-6 affected scanlines in each chunk.
        low, high = v0.min(), v0.max()+2
        size = w*(high-low)
        for va in (v0, v0+1):
            for ua in (u0, u0+1):
                index = (va-low)*w+ua
                mass2 = mass*(1-np.abs(pu-ua))*(1-np.abs(pv-va))
                for j, value in enumerate((*rgb.T, 1., bside[col])):
                    output[low:high, :, j] += np.bincount(index, mass2*value, minlength=size).reshape(-1, w)
    return output
