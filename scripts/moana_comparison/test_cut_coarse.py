"""Small sparse fixtures for the Moana coarse-grid cutter. No renderer required."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from LargeSceneVoxelization.tests.test_visibility_pipeline import extension, fingerprint, scratch_directory
from scripts.moana_comparison.cut_coarse import cut


def fixture(path, cells):
    # Each octant path is a tuple. Lexicographic order at one depth gives BFS order.
    paths = [tuple(sum(((p >> level) & 1) << i for i, p in enumerate(xyz))
                   for level in reversed(range(10))) for xyz in cells]
    layers = [sorted({p[:n] for p in paths}) for n in range(11)]
    order = [p for layer in layers for p in layer]
    index = {p: i for i, p in enumerate(order)}
    counts = list(map(len, layers))
    payloads = sum(counts[-4:])
    grid = bytearray(struct.pack("<6f3I4xQ3I11I", -4, 0, 26, 1, 1, 1, 1024, 1024, 1024,
                                 payloads, 0, 0, 10, *counts))
    geometry, directory, lobes = bytearray(), bytearray(), bytearray()
    for p in order:
        children = [i for i in range(8) if p + (i,) in index]
        base = index[p + (children[0],)] if children else 0
        mask = sum(1 << i for i in children)
        payload = len(geometry) // 176 if len(p) >= 7 else 0xffffffff
        grid.extend(struct.pack("<3I", base, mask, payload))
        if len(p) < 7:
            continue
        geometry.extend(bytes(p).ljust(176, b"\0"))
        sources = (0, 1, 0x41, 255)[sum(p) % 4]
        directory.extend(struct.pack("<IIf", len(lobes) // 44, sources, float(sum(p))))
        for bit in range(8):
            if sources & (1 << bit):
                lobes.extend(struct.pack("<11f", 1, 0, 0, 1, .5, bit, .4, .3, 0, 0, 0))
    grid.extend(geometry)
    path.write_bytes(grid)
    h = struct.pack("<8I4Q4I", 0x32544d56, 2, 80, 12, payloads, 8, 10, 3,
                    *fingerprint(grid), 0, 0, 0, 0, 0, 0)
    path.with_suffix(".bin.vmat").write_bytes(h + directory + lobes)
    path.with_suffix(".bin.meta").write_text(
        "format=FalcorVoxelization\nversion=4\nmaxDepth=10\ngeneratedLodLevels=3\n"
        "projectionEncoding=octahedral\nprojectionResolution=4\n"
        f"totalNodes={len(order)}\nbinarySize={len(grid)}\n", encoding="ascii")


class CutTest(unittest.TestCase):
    def test_aligned_cut(self):
        with scratch_directory(Path.cwd()) as folder:
            src = folder / "source.bin"
            dst = src.parent / "cut" / "out.bin"
            expected = src.parent / "reference.bin"
            outside = [(255, 320, 896), (384, 320, 896), (256, 384, 896), (256, 320, 960),
                       (1023, 1023, 1023), (0, 0, 0)]
            inside = [(256, 320, 896), (257, 321, 897), (350, 332, 900), (383, 383, 959)]
            fixture(src, outside + inside)
            fixture(expected, outside)
            original = src.read_bytes()
            with self.assertRaises(FileExistsError):
                cut(src, src)
            with self.assertRaises(ValueError):
                cut(src, dst, low=(257, 320, 896))
            cut(src, dst)
            self.assertEqual(src.read_bytes(), original)
            self.assertEqual(dst.read_bytes(), expected.read_bytes())
            self.assertEqual(dst.with_suffix(".bin.vmat").read_bytes(), expected.with_suffix(".bin.vmat").read_bytes())
            extension(dst, 3, with_masks=False)
            with self.assertRaises(FileExistsError):
                cut(src, dst)

    def test_multiple_boxes_union(self):
        with scratch_directory(Path.cwd()) as folder:
            src = folder / "src.bin"
            dst = folder / "cut" / "out.bin"
            expected = folder / "reference.bin"
            outside = [(384, 320, 896), (416, 352, 928), (384, 351, 928),
                       (384, 352, 927), (384, 352, 960), (8, 0, 0)]
            inside = [(256, 320, 896), (383, 383, 959), (384, 352, 928),
                      (415, 383, 959), (7, 7, 7)]
            fixture(src, outside + inside)
            fixture(expected, outside)
            boxes = [((384, 352, 928), (416, 384, 960)),
                     ((376, 352, 928), (392, 384, 960)),
                     ((0, 0, 0), (8, 8, 8))]
            for invalid in [((1, 0, 0), (8, 8, 8)), ((0, 0, 0), (1032, 8, 8))]:
                with self.assertRaises(ValueError):
                    cut(src, dst, additional_boxes=[*boxes, invalid])
                self.assertFalse(dst.parent.exists())
            cut(src, dst, additional_boxes=iter(boxes))
            self.assertEqual(dst.read_bytes(), expected.read_bytes())
            self.assertEqual(dst.with_suffix(".bin.vmat").read_bytes(), expected.with_suffix(".bin.vmat").read_bytes())
            extension(dst, 3, with_masks=False)

    def test_custom_cut_and_empty_result(self):
        with scratch_directory(Path.cwd()) as folder:
            src = folder / "src.bin"
            expected = folder / "reference.bin"
            fixture(src, [(0, 0, 0), (7, 7, 7), (8, 0, 0)])
            for width, remaining in ((8, [(8, 0, 0)]), (16, [])):
                dst = folder / str(width) / "out.bin"
                fixture(expected, remaining)
                cut(src, dst, low=(0, 0, 0), high=(width, 8, 8))
                self.assertEqual(dst.read_bytes(), expected.read_bytes())
                extension(dst, 3, with_masks=False)

    def test_reject_bad_input_fingerprint(self):
        with scratch_directory(Path.cwd()) as folder:
            src = folder / "src.bin"
            dst = folder / "cut" / "out.bin"
            fixture(src, [(256, 320, 896), (100, 200, 300)])
            with src.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\xff")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                cut(src, dst)
            self.assertFalse(dst.with_suffix(".bin.meta").exists())


if __name__ == "__main__":
    unittest.main()
