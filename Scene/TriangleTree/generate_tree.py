"""Regenerate TriangleTree.obj and its textures with Python and NumPy."""

import math
from itertools import product
from pathlib import Path
import random
import struct
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
UP = np.array([0.0, 1.0, 0.0])
# Bark, young wood, petioles, then six greens from shaded to new growth.
PALETTE = [(103, 79, 58), (125, 101, 70), (128, 127, 67), (71, 110, 69),
           (83, 125, 67), (101, 139, 72), (126, 154, 75), (148, 168, 83), (166, 179, 90)]


def unit(v):
    return v / np.linalg.norm(v)


def radial(angle):
    return np.array([math.cos(angle), 0, math.sin(angle)])


def write_png(path, image):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    image = np.asarray(image, dtype=np.uint8)
    h, w, _ = image.shape
    pixels = b"".join(b"\0" + row.tobytes() for row in image)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(pixels, 9)) + chunk(b"IEND", b""))


class Tree:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.vertices = []
        self.faces = []
        self.branches = 0
        self.leaves = 0
        self.leaf_bins = {}

    def vertex(self, p):
        self.vertices.append(p)
        return len(self.vertices) - 1

    def face(self, loop, color):
        for i in range(1, len(loop) - 1):
            self.faces.append((loop[0], loop[i], loop[i+1], color))

    def join(self, a, b, color):
        # Zip two oriented boundary loops, including sockets with a different side count.
        center_a = np.mean([self.vertices[i] for i in a], axis=0)
        center_b = np.mean([self.vertices[i] for i in b], axis=0)
        axis = unit(center_b - center_a)
        def transverse(i, center):
            v = self.vertices[i] - center
            return unit(v - axis * np.dot(v, axis))
        frame_a = [transverse(i, center_a) for i in a]
        frame_b = [transverse(i, center_b) for i in b]
        n, m = len(a), len(b)
        offset = max(range(m), key=lambda j: sum(np.dot(v, frame_b[(j + round(k*m/n)) % m])
                                                   for k, v in enumerate(frame_a)))
        b = b[offset:] + b[:offset]
        i = j = 0
        while i < n or j < m:
            if (i + 1) * m <= (j + 1) * n:
                self.face([a[i % n], a[(i+1) % n], b[j % m]], color)
                i += 1
            else:
                self.face([a[i % n], b[(j+1) % m], b[j % m]], color)
                j += 1

    def stem(self, points, radii, sides, color, socket=None):
        self.branches += 1
        rings = []
        side = np.array([1., 0., 0.])
        for i, (p, r) in enumerate(zip(points, radii)):
            tangent = UP if socket is None and i == 0 else unit(points[min(i+1, len(points)-1)] - points[max(i-1, 0)])
            side = unit(side - tangent * np.dot(side, tangent))
            other = np.cross(tangent, side)
            rings.append([self.vertex(p + r * (math.cos(a) * side + math.sin(a) * other))
                          for a in np.arange(sides) * (2 * math.pi / sides)])
        if socket is None:
            self.face(rings[0][::-1], color)
        else:
            self.join(socket, rings[0], color)
        self.face(rings[-1], color)
        # Delay writing the side quads so each child can use an open socket on its parent.
        panels = []
        for lower, upper in zip(rings, rings[1:]):
            panels.append([[lower[k], lower[(k+1) % sides], upper[(k+1) % sides], upper[k]] for k in range(sides)])
        return panels

    def find_socket(self, panels, segment, toward):
        belt = panels[segment]
        centers = [np.mean([self.vertices[i] for i in q], axis=0) if q else None for q in belt]
        center = np.mean([p for p in centers if p is not None], axis=0)
        k = max((i for i in range(len(belt)) if belt[i]), key=lambda i: np.dot(centers[i] - center, toward))
        return k, centers[k]

    def close_stem(self, panels, color):
        for belt in panels:
            for quad in belt:
                if quad:
                    self.face(quad, color)

    def reserve_leaf(self, points, normal):
        # Keep air between blades: overlapping closed leaves can reverse the
        # inside/outside sign in the renderer's parity-based mesh distance field.
        lower = points.min(axis=0) - .002
        upper = points.max(axis=0) + .002
        lo = np.floor(lower / .22).astype(int)
        hi = np.floor(upper / .22).astype(int)
        cells = list(product(*(range(a, b+1) for a, b in zip(lo, hi))))
        outline = points[[0, 3, 4]]
        edges = np.roll(outline, -1, axis=0) - outline
        axes = np.array([normal] + [unit(np.cross(normal, edge)) for edge in edges]).T
        projections = points @ axes
        near, far = projections.min(axis=0) - .002, projections.max(axis=0) + .002
        for cell in cells:
            for low2, high2, old, axes2, near2, far2 in self.leaf_bins.get(cell, ()):
                if np.any(high2 < lower) or np.any(upper < low2):
                    continue
                a, b = old @ axes, points @ axes2
                if (np.all(a.max(axis=0) >= near) and np.all(a.min(axis=0) <= far)
                    and np.all(b.max(axis=0) >= near2) and np.all(b.min(axis=0) <= far2)):
                    return False
        entry = (lower, upper, points, axes, near, far)
        for cell in cells:
            self.leaf_bins.setdefault(cell, []).append(entry)
        return True

    def leaf(self, panels, segment, bearing):
        rng = self.rng
        length = rng.uniform(.16, .27)
        half_width = length * rng.uniform(.27, .40)
        thick = rng.uniform(.018, .028)
        forward = unit(radial(bearing) + rng.uniform(-.66, .76) * UP)
        across = unit(np.cross(forward, UP))
        roll = rng.uniform(-.85, .85)
        across = math.cos(roll) * across + math.sin(roll) * np.cross(forward, across)
        normal = np.cross(across, forward)
        k, p = self.find_socket(panels, segment, forward)
        base = p + rng.uniform(.045, .083) * forward + .008 * UP
        neck = .0038
        # A three-corner silhouette: four collinear base positions leave a central
        # socket for the petiole. Lift the midrib to fold the blade along its length.
        top, bottom = [], []
        for x, lift in [(-half_width, 0), (-neck, .15*half_width), (neck, .15*half_width), (half_width, 0)]:
            p = base + x * across + lift * normal
            top.append(p + .5 * thick * normal)
            bottom.append(p - .5 * thick * normal)
        tip = base + length * forward + rng.uniform(-.12, .02) * length * normal
        top.append(tip + .21 * thick * normal)
        bottom.append(tip - .21 * thick * normal)
        color = rng.choices(range(3, len(PALETTE)), weights=(2, 4, 6, 4, 2, 1))[0]
        if not self.reserve_leaf(np.array(top + bottom), normal):
            return
        socket, panels[segment][k] = panels[segment][k], None
        top = [self.vertex(p) for p in top]
        bottom = [self.vertex(p) for p in bottom]
        for i in range(3):
            self.face([top[i], top[i+1], top[4]], color)
            self.face([bottom[i+1], bottom[i], bottom[4]], color)
        for i in range(5):
            j = (i+1) % 5
            edge = [top[j], top[i], bottom[i], bottom[j]]
            if i == 1:
                self.join(socket, edge[::-1], 2)
            else:
                self.face(edge, color)
        self.leaves += 1

    def shoot(self, parent, segment, angle, reach, rise, radius, order):
        rng = self.rng
        direction, sideways = radial(angle), radial(angle + math.pi/2)
        k, origin = self.find_socket(parent, segment, direction + .4*UP)
        socket, parent[segment][k] = parent[segment][k], None
        count = (9, 7, 7)[order]
        bend = rng.uniform(-.22, .22) * reach
        points, radii = [], []
        for i in range(count+1):
            t = .055 + .945*i/count
            points.append(origin + reach*t*direction + rise*(.61*t + .39*t*t)*UP
                          + bend*math.sin(math.pi*t)*sideways)
            radii.append(radius * (1 - .79*t))
        color = 0 if order == 0 else 1
        panels = self.stem(points, radii, (8, 7, 5)[order], color, socket)
        sign = rng.choice((-1, 1))
        for i in range(1, count):
            sign = -sign
            t = (i + .5)/count
            if order == 2:
                self.leaf(panels, i, angle + sign*rng.uniform(.58, 1.65))
                if i % 2 == 1:
                    self.leaf(panels, i, angle - sign*rng.uniform(.58, 1.65))
            elif order == 0 or i in (1, 2, 4, 5, 6):
                factor = (1.22 - .40*t) * rng.uniform(.78, 1.15)
                child_reach = (.41*reach + .20 if order == 0 else .39*reach + .18)*factor
                child_rise = (.35 if order == 0 else .16)*factor + rng.uniform(-.05, .20)
                child_angle = angle + sign*rng.uniform(.5, 1.45)
                self.shoot(panels, i, child_angle, child_reach, child_rise,
                           max(.010, radius*(1-.6*t)*.51), order+1)
        self.close_stem(panels, color)

    def grow(self):
        count, height = 26, 4.9
        points, radii = [], []
        for i in range(count+1):
            t = i/count
            points.append(np.array([.17*math.sin(5*t)+.09*t, height*t, .12*math.sin(7*t)-.12*t]))
            radii.append(.010 + .166*(1-t)**1.20 + .070*math.exp(-25*t))
        trunk = self.stem(points, radii, 11, 0)
        for j, i in enumerate([6, 8, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25]):
            t = (i + .5)/count
            angle = j*math.pi*(3-math.sqrt(5)) + self.rng.uniform(-.26, .26)
            reach = (.17 + 1.7*math.sin(math.pi*(t**.85))**.76) * self.rng.uniform(.84, 1.12)
            self.shoot(trunk, i, angle, reach, (.36 + .95*(1-t))*self.rng.uniform(.8, 1.25),
                       max(.020, .091*(1-t)**.75), 0)
        self.close_stem(trunk, 0)

    def write(self):
        # Both Falcor's mesh importer and the GPIS nearest-triangle UV lookup
        # can use this single atlas for wood, stems and all leaf colors.
        with (HERE / "TriangleTree.obj").open("w", newline="\n", encoding="ascii") as f:
            f.write("mtllib TriangleTree.mtl\no TriangleTree\n")
            for x, y, z in self.vertices:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for col in range(len(PALETTE)):
                for u, v in ((.25, .25), (.75, .25), (.50, .75)):
                    f.write(f"vt {(col+u)/len(PALETTE):.7f} {v}\n")
            f.write("usemtl Tree\ns off\n")
            for a, b, c, col in self.faces:
                uv = 3*col + 1
                f.write(f"f {a+1}/{uv} {b+1}/{uv+1} {c+1}/{uv+2}\n")
        atlas = np.repeat(np.array(PALETTE)[None,:,:], 16, axis=1)
        write_png(HERE / "TreePalette.png", np.repeat(atlas, 16, axis=0))
        sky = np.linspace([176, 202, 216], [241, 237, 222], 16)
        write_png(HERE / "Daylight.png", np.repeat(sky[:,None,:], 32, axis=1))


if __name__ == "__main__":
    tree = Tree(seed=27188)
    tree.grow()
    tree.write()
    print(f"{tree.branches} woody stems (including trunk), {tree.leaves} leaves, {len(tree.faces)} triangles")
