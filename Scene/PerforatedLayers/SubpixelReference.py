"""Independent pinhole-camera reference for the closed, perforated two-plate mesh."""

from functools import lru_cache
from pathlib import Path

import numpy as np


# Linear albedo of the uniform front/rear patches in Albedo.png.
_COLORS = ((np.array([243, 89]) / 255. + .055) / 1.055) ** 2.4


@lru_cache(maxsize=1)
def _mesh():
    vertices, faces = [], []
    for line in Path(__file__).with_name("PerforatedLayers.obj").read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["v"]:
            vertices.append([float(v) for v in fields[1:4]])
        elif fields[:1] == ["f"]:
            faces.append([int(v.split("/")[0]) - 1 for v in fields[1:]])
    vertices = np.array(vertices)
    triangles = vertices[np.array(faces)]
    rear_bottom, rear_top, front_bottom, front_top = np.unique(vertices[:, 2])

    # The top faces form an axis-aligned grid of quads, each split into two triangles.
    top = triangles[(triangles[:, :, 2] == front_top).all(axis=1), :, :2]
    xs, ys = (np.unique(top[:, :, axis]) for axis in range(2))
    solid = {(*t.min(axis=0), *t.max(axis=0)) for t in top}
    holes = [(a, b, c, d) for a, c in zip(xs[:-1], xs[1:]) for b, d in zip(ys[:-1], ys[1:])
             if (a, b, c, d) not in solid]
    if len(holes) != 4:
        raise ValueError("Expected the four separate rectangular through holes of PerforatedLayers.obj.")
    rear = vertices[vertices[:, 2] == rear_top, :2]
    return (vertices, np.array(faces), (xs[0], ys[0], xs[-1], ys[-1]), holes,
            (*rear.min(axis=0), *rear.max(axis=0)), front_top, front_bottom, rear_top)


def _tent_cdf(t):
    return .5 * np.clip(1. + t, 0., 1.) ** 2 + .5 * (1. - np.clip(1. - t, 0., 1.) ** 2)


def _rect_mass(rect, width, height):
    x0, y0, x1, y1 = rect
    x = np.arange(width) + .5
    y = np.arange(height) + .5
    mx = np.maximum(0., _tent_cdf(x1 - x) - _tent_cdf(x0 - x))
    my = np.maximum(0., _tent_cdf(y1 - y) - _tent_cdf(y0 - y))
    return my[:, None] * mx[None, :]


def _overlap(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _quadrature_axis(screen_vertices, extent, order):
    centers = np.arange(extent) + .5
    cuts = np.unique(np.concatenate((centers, centers-1., centers+1., np.clip(screen_vertices, -.5, extent+.5))))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    widths = np.diff(cuts)
    points = (cuts[:-1, None] + (.5 * widths[:, None]) * (nodes[None, :] + 1.)).ravel()
    weights = (.5 * widths[:, None] * weights[None, :]).ravel()
    weights = np.maximum(0., 1. - np.abs(centers[:, None] - points)) * weights
    return points, weights


def _depth_integrals(vertices_px, distances_z, faces, width, height, focal_px, camera_z, order):
    # Rasterize the actual triangles at Gauss points; inverse axial distance is affine in screen space.
    x, wx = _quadrature_axis(vertices_px[:, 0], width, order)
    y, wy = _quadrature_axis(vertices_px[:, 1], height, order)
    first = np.full((len(y), len(x)), np.inf)
    for face in faces:
        a, b, c = vertices_px[face]
        e1, e2 = b - a, c - a
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1.e-15:
            continue
        low, high = vertices_px[face].min(axis=0), vertices_px[face].max(axis=0)
        ix = slice(*np.searchsorted(x, [low[0], high[0]]))
        iy = slice(*np.searchsorted(y, [low[1], high[1]]))
        dx, dy = x[None, ix] - a[0], y[iy, None] - a[1]
        w_b = (dx * e2[1] - dy * e2[0]) / det
        w_c = (e1[0] * dy - e1[1] * dx) / det
        w_a = 1. - w_b - w_c
        inside = (w_a >= -1.e-12) & (w_b >= -1.e-12) & (w_c >= -1.e-12)
        za, zb, zc = distances_z[face]
        t = 1. / (w_a / za + w_b / zb + w_c / zc)
        dest = first[iy, ix]
        np.minimum(dest, t, where=inside, out=dest)
    hit = np.isfinite(first)
    front = first < camera_z
    rear = hit & ~front
    ray_length = np.sqrt(1. + ((x - width*.5) / focal_px)[None, :]**2 + ((y - height*.5) / focal_px)[:, None]**2)
    distance = np.where(hit, first, 0.) * ray_length

    def integrate(value):
        return (wy @ value) @ wx.T

    return integrate(front), integrate(rear), integrate(distance*front), integrate(distance*rear)


def reference(width, height, camera_z, focal_length, frame_height=24., offset=(0., 0.), depth_order=4):
    """Return H×W linear first-hit observables for a camera looking straight down -Z.

    Coverage and unconditional albedo integrate the separable unit-radius tent exactly.
    Front/rear depths are conditional world-space ray lengths, evaluated using Gaussian
    quadrature on projected vertex and tent breakpoints. Misses contribute zero to depth_mass.
    """
    vertices, faces, outline, holes, rear_outline, near, far, rear_z = _mesh()
    ox, oy = offset
    if not (camera_z > near and outline[0] <= ox <= outline[2] and outline[1] <= oy <= outline[3]):
        raise ValueError("The analytic silhouette requires the camera above the projected plate footprint.")
    focal_px = height * focal_length / frame_height

    def project(rect, z):
        scale = focal_px / (camera_z - z)
        x0, y0, x1, y1 = rect
        return (width*.5 + (x0-ox)*scale, height*.5 - (y1-oy)*scale,
                width*.5 + (x1-ox)*scale, height*.5 - (y0-oy)*scale)

    outer = project(outline, near)
    back = project(rear_outline, rear_z)
    rear = _rect_mass(back, width, height) - _rect_mass(_overlap(outer, back), width, height)
    front = _rect_mass(outer, width, height)
    for hole in holes:
        # A straight ray clears the entire finite tunnel iff it clears both rectangular mouths.
        clear = _overlap(project(hole, near), project(hole, far))
        front -= _rect_mass(clear, width, height)
        rear += _rect_mass(_overlap(clear, back), width, height)
    front, rear = np.maximum(front, 0.), np.maximum(rear, 0.)
    top = project(holes[0], near)
    distance_z = camera_z - vertices[:, 2]
    screen = (vertices[:, :2] - offset) * (focal_px/distance_z)[:, None] * [1., -1.] + [width*.5, height*.5]
    sampled_front, sampled_rear, fd, rd = _depth_integrals(screen, distance_z, faces, width, height,
                                                            focal_px, camera_z, depth_order)
    # The triangle-derived visibility is an independent check on the analytic aperture integrals.
    np.testing.assert_allclose(sampled_front, front, atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(sampled_rear, rear, atol=2.e-11, rtol=0.)

    def conditional(integral, p):
        return np.divide(integral, p, out=np.full_like(integral, np.nan), where=p > 1.e-14)

    return {"front": front, "rear": rear, "miss": np.clip(1. - front - rear, 0., 1.),
            "albedo": _COLORS[0]*front + _COLORS[1]*rear, "hole_pixels": (top[2]-top[0], top[3]-top[1]),
            "depth_mass": fd+rd, "front_depth": conditional(fd, front), "rear_depth": conditional(rd, rear)}


def camera_directions(width, height, focal_length, seeds, frame_height=24.):
    """Unit directions in camera-local coordinates, following GPISCameraRay.slang."""
    def hash32(x):
        x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
        x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
        return x ^ (x >> 16)

    def tent(bits):
        u = ((bits >> 9).astype(np.float32) + .5) / 8388608.
        return np.where(u < .5, np.sqrt(2.*u)-1., 1.-np.sqrt(2.*(1.-u)))

    frame = np.atleast_1d(np.asarray(seeds, dtype=np.uint32))[:, None, None]
    pixels = np.arange(width*height, dtype=np.uint32).reshape(height, width)
    seed = hash32(pixels ^ hash32(frame + np.uint32(0x85ebca6b)))
    focal_px = height * focal_length / frame_height
    dx = (np.arange(width, dtype=np.float32) + (.5-width*.5) + tent(hash32(seed))) / focal_px
    dy = (np.arange(height, dtype=np.float32)[:, None] + (.5-height*.5) + tent(hash32(seed + np.uint32(1)))) / focal_px
    length = np.sqrt(1. + dx*dx + dy*dy)
    return np.stack((dx, -dy, -np.ones_like(dx)), axis=-1) / length[..., None]


def ray_z(width, height, camera_z, focal_length, seeds, frame_height=24.):
    """Signed unit-ray Z per seed and pixel for the axial camera."""
    return camera_directions(width, height, focal_length, seeds, frame_height)[..., 2]
