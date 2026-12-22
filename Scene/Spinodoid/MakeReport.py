"""Build a self-contained Chinese report from linear render buffers and measurements."""

import base64
import json
import struct
import zlib

import numpy as np

from Design import ANGLES, THICK, N, OUT, HERE, SIDE
from Benchmark import read, LEVELS, MODES
from Screen import unpack
from Measure import write
from Camera import roi


def inline(buf):
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def encode(x):
    # Encode measured display intensities without a third-party image library.
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w = x.shape[:2]
    assert x.dtype == np.uint8 and (x.ndim == 2 or x.shape[-1] == 3)
    header = struct.pack(">IIBBBBB", w, h, 8, 0 if x.ndim == 2 else 2, 0, 0, 0)
    raw = b"".join(b"\0" + r.tobytes() for r in x)
    return inline(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 5))
        + chunk(b"IEND", b"")
    )


def srgb(f):
    x = np.clip(f, 0.0, 1.0)
    return np.rint(255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1.0 / 2.4) - 0.055)).astype(
        np.uint8
    )


def structure():
    raw = np.load(OUT / "raw.npy", mmap_mode="r")
    printed = unpack()
    sections = {}
    # Encode the exact phase differences between the two binary designs.
    colors = np.array([[242, 244, 239], [205, 89, 51], [37, 160, 165], [29, 53, 63]], np.uint8)
    for axis, ax in [("Z", 0), ("X", 2), ("Y", 1)]:
        slices = []
        for k in range(12, N, 25):
            a = raw.swapaxes(0, ax)[k]
            b = printed.swapaxes(0, ax)[k]
            idx = (a < 0.0).astype(np.uint8) + 2 * b.astype(np.uint8)
            # XY has up=Y, XZ has up=Z, YZ has up=Z.
            if axis == "X":
                idx = idx.T
            slices.append(dict(k=k + 1, url=encode(colors[idx[::-1]])))
        sections[axis] = slices
    return sections


def transport():
    rows = read(OUT / "native.csv")
    entries = {}
    for a in ANGLES:
        for t in THICK:
            tag = f"{a}-{t}"
            with np.load(OUT / "camera" / f"ref-{tag}.npz") as data:
                ref = data["image"]
                keep = data["roi"]
                spp = int(data["spp"])
            entry = dict(ref=encode(srgb(ref)), roi=encode(keep.astype("uint8") * 255), spp=spp)
            for level in LEVELS:
                fluid = level in ("0", "design")
                record = {}
                for method in MODES:
                    (row,) = [
                        r
                        for r in rows
                        if r["level"] == level
                        and r["method"] == method
                        and int(r["angle"]) == a
                        and int(r["eighth"]) == t
                    ]
                    with np.load(OUT / "native" / f"{method}-{level}-{tag}.npz") as src:
                        frame = src["image"].astype(float)
                        assert abs(float(row["estimate"]) - frame[keep].mean()) < 1.0e-7
                        assert int(src["spp"]) == 256 and len(frame) == 256
                    if fluid:
                        # Only compare full-depth rays. The homogeneous control
                        # uses a constant patch with the parallel reference T.
                        frame = np.where(keep, frame, 1.0)
                    record["value"] = 100.0 * float(row["reference"])
                    record[method] = dict(
                        t=100.0 * float(row["estimate"]),
                        img=encode(srgb(frame)),
                        error=float(row["error_pp"]),
                    )
                if fluid and "plane" not in entry:
                    entry["plane"] = encode(srgb(np.where(keep, record["value"] / 100.0, 1.0)))
                entry[level] = record
            entries[tag] = entry
    return entries


def lighting():
    paths = {}
    rows = []
    for a in [0, 20]:
        key = str(a)
        path = OUT / f"mesh-{a}.npz"
        with np.load(path) as src:
            assert src["angle"] == a and src["projection_spread"].max() < 0.01
            pt = src["image"]
            w = len(pt)
        valid = roi((w, 1.48, 32.0, a, 8))
        paths[key] = dict(mesh=encode(srgb(pt)))

        def error(x):
            return 100.0 * float(np.abs((x - pt)[valid]).mean(dtype=float))

        for level in LEVELS:
            pair = {}
            for method in ["macro", "dual"]:
                path = OUT / "reflect" / f"{method}-{level}-{a}-8.npz"
                with np.load(path) as data:
                    frame = data["image"]
                    assert data["reflect"] and int(data["spp"]) == 512 and frame.shape == pt.shape
                paths[key][method + level] = encode(srgb(frame))
                pair[method] = frame
            if len(pair) == 2:
                m, d = pair.values()
                rows.append(
                    dict(
                        level=level,
                        angle=a,
                        macro_pt_100=error(m),
                        dual_pt_100=error(d),
                        macro_dual_100=100.0 * float(np.abs((m - d)[valid]).mean(dtype=float)),
                    )
                )
    if rows:
        write(rows, OUT / "lighting.csv")
    return paths, rows


def main():
    def info(stem):
        return json.loads((OUT / (stem + ".json")).read_text())

    def data(stem):
        file = OUT / (stem + ".csv")
        return read(file) if file.exists() else []

    series, rows = lighting()
    pack = dict(
        side=SIDE,
        photo=inline((OUT / "specimen.png").read_bytes()),
        angles=ANGLES,
        thickness=THICK,
        scores=data("scores"),
        specimen=info("screen"),
        mesh=info("mesh"),
        layers=data("layers"),
        reference=data("reference"),
        ensemble=data("ensemble"),
        source=info("ensemble"),
        memory=info("memory"),
        geometry=data("geometry"),
        batch=data("cohort"),
        batchScore=data("cohort-scores"),
        reflect=series,
        lighting=rows,
        sections=structure(),
        samples=transport(),
    )
    js = json.dumps(pack, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = (HERE / "Template.html").read_text(encoding="utf8").replace("/*DATA*/", js)
    (OUT / "report.html").write_text(html, encoding="utf8")
    print(
        "offline report",
        len(html),
        "characters",
        len(pack["batch"]),
        "batch groups",
        len(rows),
        "reflection pairs",
    )


if __name__ == "__main__":
    main()
