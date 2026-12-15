"""Compare linear WeatheredStatue captures with the matching filtered mesh PT."""
import argparse
import csv
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter


OUT = Path(__file__).resolve().parents[2]/"build/WeatheredStatue/experiment"
METHODS = ("pt", "mean", "macro", "lattice")
MATERIALS = ("Lambert", "Glossy", "Metal")
VIEWS = ("full", "close")
LUMA = np.array([.2126, .7152, .0722])


def display(hdr):
    """Fixed exposure, per-channel Reinhard and sRGB encoding."""
    x = np.maximum(hdr, 0.)
    x = x/(1.+x)
    return np.where(x <= .0031308, 12.92*x, 1.055*x**(1./2.4)-.055)


def pixels(values):
    return np.rint(255*values.clip(0., 1.)).astype(np.uint8)


def write_png(path, rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data))+tag+data+struct.pack(">I", zlib.crc32(tag+data))

    h, w, channels = rgb.shape
    if channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected 8-bit RGB")
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    scan = b"".join(b"\0"+row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", header)+chunk(b"IDAT", zlib.compress(scan))+chunk(b"IEND", b""))


def read(path, shape):
    x = np.load(path, allow_pickle=False).astype(np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite array {shape} in {path}")
    return x


def read_capture(folder, key):
    meta = json.loads((folder/f"{key}.json").read_text(encoding="utf-8-sig"))
    n = meta["size"]
    if meta["spp"] < 1 or n < 1:
        raise ValueError(f"Invalid capture metadata in {folder}/{key}.json")
    return read(folder/f"{key}.npy", (n,n,3)), meta


def relative(test, ref):
    return float(test/ref-1.) if ref > 1.e-12 else None


class Reference:
    """All weights and highlight thresholds come from PT and are held fixed."""
    def __init__(self, rgb, mask):
        if mask.min() < -.0001 or mask.max() > 1.0001 or mask.sum() <= 0.:
            raise ValueError("Invalid mesh PT coverage")
        self.mask = mask.clip(0.,1.)
        self.rgb = rgb
        self.tm = display(rgb)
        self.low = display(gaussian_filter(rgb, sigma=(1,1,0)))
        self.y = np.average(rgb @ LUMA, weights=self.mask)
        # Keep the sky out of the high tail, even when a bright sky is just
        # one pixel away. Use the same normalized spatial filter on each image.
        self.core = self.mask >= .99
        self.denom = gaussian_filter(self.core.astype(float), sigma=1).clip(min=1.e-10)
        self.bright = np.zeros_like(self.core)
        self.p99 = self.threshold = None
        if self.core.sum() >= 20:
            y = self.smoothed_y(rgb)
            self.threshold, self.p99 = np.percentile(y[self.core], [95., 99.])
            self.bright = (y >= self.threshold) & self.core

    def smoothed_y(self, rgb):
        return gaussian_filter((rgb @ LUMA)*self.core, sigma=1)/self.denom

    def compare(self, rgb):
        tm = display(rgb)
        error = np.abs(tm-self.tm)
        low = display(gaussian_filter(rgb, sigma=(1,1,0)))

        def weighed(v):
            return float(np.average(v.mean(axis=-1), weights=self.mask))

        row = dict(fg_mae=weighed(error), fg_hdr_rmse=weighed((rgb-self.rgb)**2)**.5,
                   fg_lowpass_mae=weighed(np.abs(low-self.low)), full_mae=float(error.mean()),
                   y_bias=relative(np.average(rgb @ LUMA, weights=self.mask), self.y),
                   highlight_mae=None, highlight_iou=None, p99_y=None, p99_bias=None,
                   pt_p99_y=self.p99, pt_highlight_y=self.threshold)
        marked = pixels(tm*.38)
        if self.threshold is not None:
            y = self.smoothed_y(rgb)
            p99 = float(np.percentile(y[self.core], 99.))
            bright = (y >= self.threshold) & self.core
            both = bright & self.bright
            row.update(highlight_mae=float(error[self.bright].mean()),
                       highlight_iou=float(both.sum()/(bright | self.bright).sum()),
                       p99_y=p99, p99_bias=relative(p99,self.p99))
            marked[both] = (86,229,198)
            marked[bright & ~self.bright] = (255,170,77)
            marked[self.bright & ~bright] = (190,151,255)
        return row, dict(rgb=pixels(tm), error=pixels(4.*error), highlight=marked)


# Compact 5 by 7 capitals for annotated PNGs without a platform-specific font.
FONT = dict(zip(" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-", (
    "0000000000", "7e0909097e", "7f49494936", "3e41414122", "7f4141221c", "7f49494941",
    "7f09090901", "3e4141497a", "7f0808087f", "00417f4100", "2040413f01", "7f08142241",
    "7f40404040", "7f020c027f", "7f0408107f", "3e4141413e", "7f09090906", "3e4151215e",
    "7f09192946", "4649494931", "01017f0101", "3f4040403f", "1f2040201f", "7f2018207f",
    "6314081463", "0304780403", "6151494543", "3e4549513e", "00427f4000", "4261514946",
    "2241494936", "1814127f10", "2745454539", "3c4a494930", "0171090503", "3649494936",
    "064949291e", "0060600000", "0808080808")))


def caption(box, label, color, scale=2):
    data = bytes.fromhex("00".join(FONT[c] for c in label.upper()))
    glyphs = np.unpackbits(np.frombuffer(data,np.uint8)[:,None], axis=1, bitorder="little").T[:7]
    scale = max(1,min(scale,box.shape[1]//glyphs.shape[1]))
    mask = glyphs.repeat(scale,0).repeat(scale,1).astype(bool)
    y, x = (np.array(box.shape[:2])-mask.shape)//2
    box[y:y+mask.shape[0], x:x+mask.shape[1]][mask] = color


def montage(path, groups, channel):
    size = max(224, min(384, max(g["size"] for g, _ in groups)))
    gap, title, left, foot = 5, 46, 154, 20
    stride = size+foot+gap
    canvas = np.full((title+stride*len(groups), left+4*(size+gap),3),(22,32,43),np.uint8)
    white, mint = (236,243,247), (118,233,201)
    caption(canvas[:title,:left], "RGB" if channel=="rgb" else "ERROR 4X", mint)
    for col, name in enumerate(("Mesh PT","Mean Only","Macrofacet","Lattice")):
        x = left+col*(size+gap)
        caption(canvas[:title,x:x+size],name,white)
    for i, (g, images) in enumerate(groups):
        y = title+i*stride
        labels = [g["material"], g["view"], f"GRID {g['grid']}", f"{g['size']} PX"]
        for j, label in enumerate(labels):
            sy = y+size//2-56+j*28
            caption(canvas[sy:sy+28,:left],label,mint if j==0 else white,2 if j<2 else 1)
        idx = np.arange(size)*g["size"]//size
        for col, method in enumerate(METHODS):
            x = left+col*(size+gap)
            mode = "rgb" if method=="pt" else channel
            canvas[y:y+size,x:x+size] = images[method][mode][idx[:,None],idx]
            caption(canvas[y+size:y+size+foot,x:x+size],f"{g['spp'][method]} SPP",white,1)
    write_png(path,canvas)


def collect(out, view, material, grid):
    folder = out/view/material
    ref, meta = read_capture(folder,"pt")
    if meta.get("view",view) != view or meta.get("material",material) != material:
        raise ValueError(f"Mismatched PT reference in {folder}")
    n = meta["size"]
    mask = read(folder/"pt-mask.npy",(n,n))
    basis = Reference(ref,mask)
    group = dict(view=view,material=material,grid=grid,size=n,spp={"pt":meta["spp"]},
                 max_surface_bounces=meta.get("max_surface_bounces"),pt_coverage=float(mask.mean()),
                 pt_highlight_y=basis.threshold,pt_p99_y=basis.p99,
                 core_pixels=int(basis.core.sum()),highlight_pixels=int(basis.bright.sum()))
    rows = []
    images = {"pt":basis.compare(ref)[1]}
    for key in METHODS[1:]:
        rgb, cfg = read_capture(folder,f"{key}-{grid}")
        group.setdefault("fine",cfg["fine"])
        if (cfg["size"] != n or cfg["grid"] != grid or cfg["fine"] != group["fine"]
                or cfg.get("view",view) != view or cfg.get("material",material) != material
                or cfg.get("method",key) != key):
            raise ValueError(f"Mismatched input dimensions in {folder}/{key}-{grid}.json")
        for field in ("position","target","focal_length","frame_height"):
            if field in cfg and field in meta and not np.allclose(meta[field],cfg[field],atol=1.e-6):
                raise ValueError(f"Camera {field} differs from the PT reference in {folder}/{key}-{grid}.json")
        group["spp"][key] = cfg["spp"]
        stats, images[key] = basis.compare(rgb)
        # The thin pedestal rim is a major source of full-view error. Keep the
        # split fixed across all methods and grids, including the reference.
        stats.update(upper_mae=None, lower_mae=None)
        if view == "full":
            split = int(.55 * n)
            err = np.abs(display(rgb) - basis.tm).mean(axis=2)
            for label, bounds in (("upper_mae",slice(split)), ("lower_mae",slice(split,None))):
                weights = basis.mask[bounds]
                if weights.sum() > 0:
                    stats[label] = float(np.average(err[bounds],weights=weights))
        rows.append(dict(view=view,material=material,grid=grid,fine=cfg["fine"],method=key,
                         size=n,spp=cfg["spp"],pt_spp=meta["spp"],**stats))
    for row in rows:
        baseline = rows[0]["fg_mae"]
        row["gain_vs_mean"] = 1.-row["fg_mae"]/baseline if baseline > 1.e-12 else None
    group["prefix"] = f"frames/{view}-{material}-{grid}"
    for method, maps in images.items():
        for mode, image in maps.items():
            if method != "pt" or mode != "error":
                write_png(out/f"{group['prefix']}-{method}-{mode}.png",image)
    return group, images, rows


def report(out=OUT, view=VIEWS, grid=(64,), material=MATERIALS):
    out = Path(out)
    (out/"frames").mkdir(parents=True,exist_ok=True)
    groups = []
    scores = dict(groups=[],rows=[],display="Reinhard per RGB channel followed by sRGB, exposure 1",
                  foreground="Weighted by PT coverage",error_multiplier=4,
                  full_view_split="Upper and lower foreground MAE split at floor(0.55 * height), excluding the pedestal from the upper crop.",
                  luminance="Y = 0.2126 R + 0.7152 G + 0.0722 B in linear RGB. Bias = test/reference - 1.",
                  highlight="Same pixels with PT coverage >= 0.99. Normalized masked Gaussian sigma 1px on linear Y. Threshold from PT P95.",
                  gain_vs_mean="1 - fg_mae / mean-only fg_mae, fractional")
    for v in view:
        for k in grid:
            for name in material:
                group, images, rows = collect(out,v,name,k)
                groups.append((group,images))
                scores["groups"].append(group)
                scores["rows"].extend(rows)
    for v in view:
        for k in grid:
            subset = [(g, images) for g, images in groups if g["view"] == v and g["grid"] == k]
            montage(out/f"{v}-{k}.png",subset,"rgb")
    montage(out/"comparison.png",groups,"rgb")
    montage(out/"error.png",groups,"error")
    with (out/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(scores["rows"][0]))
        writer.writeheader()
        writer.writerows(scores["rows"])
    (out/"metrics.json").write_text(json.dumps(scores,indent=2,allow_nan=False),encoding="utf8")
    template = Path(__file__).with_name("Compare.html.in").read_text(encoding="utf8")
    page = template.replace("/*RESULTS*/",json.dumps(scores,allow_nan=False).replace("<","\\u003c"))
    (out/"report.html").write_text(page,encoding="utf8")
    print(out/"report.html")
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--view", nargs="+", choices=VIEWS, default=VIEWS)
    p.add_argument("--grid", nargs="+", type=int, default=[64])
    p.add_argument("--material", nargs="+", choices=MATERIALS, default=MATERIALS)
    report(**vars(p.parse_args()))
