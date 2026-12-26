"""Fixed screen regions for pooling full-frame Frame 90 error maps.

The boxes include gaps between leaves, silhouettes and background. They were
chosen on archived images before the sweep. First hits are a sanity check only.
"""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CAPTURES = ROOT / "captures"
OUT = CAPTURES / "moana-frame90-equal/regions"
ARCHIVE = CAPTURES / "moana-mountain-instances/lod-nearest/frame90"
PREVIEW = CAPTURES / "moana-water-d/frame90-falcor-D100-512.png"
SHAPE = (540, 1280)
# Top-left origin, x1 and y1 excluded.
BOXES = {
    "mountains": [(512, 24, 768, 184)],
    "forest": [(48, 80, 304, 240)],
    "shrubs": [(8, 264, 88, 360), (320, 288, 416, 368)],
}


def masks():
    """Return boolean masks in the same top-to-bottom order as the EXRs."""
    result = {}
    used = np.zeros(SHAPE, dtype=bool)
    for name, boxes in BOXES.items():
        region = np.zeros(SHAPE, dtype=bool)
        for x0, y0, x1, y1 in boxes:
            if not (0 <= x0 < x1 <= SHAPE[1] and 0 <= y0 < y1 <= SHAPE[0]):
                raise ValueError(f"Invalid rectangle in {name}")
            if used[y0:y1, x0:x1].any():
                raise ValueError(f"Overlapping rectangle in {name}")
            region[y0:y1, x0:x1] = True
            used[y0:y1, x0:x1] = True
        result[name] = region
    return result


def check_hits(regions):
    """Verify the archived first-hit IDs and record their distribution per region."""
    meta = json.loads((ARCHIVE / "stats.json").read_text(encoding="utf-8"))
    diag = np.load(ARCHIVE / "diag.npy", allow_pickle=False)
    if (meta["camera"] != "Frame 90" or meta["resolution"] != list(SHAPE[::-1])
            or meta["state"] != "passed" or diag.shape != (*SHAPE, 4)):
        raise ValueError("Unexpected archived Frame 90 diagnostics")
    # outputVoxelFootprint writes (cells, cells / nodeSize, prototype + 1, 1)
    # before stochastic coverage. Zero includes triangles, ocean and misses.
    ids = diag[..., 2].astype(np.int32)
    names = ["no voxel"] + [Path(s).stem for s in meta["prototypes"]]
    if (not np.array_equal(ids, diag[..., 2]) or len(names) != len(set(names))
            or not np.array_equal(np.bincount(ids.ravel(), minlength=len(names)), meta["prototypeHits"])):
        raise ValueError("Archived prototype counts do not match the diagnostics")
    info = {}
    for name, region in regions.items():
        counts = np.bincount(ids[region], minlength=len(names))
        info[name] = dict(boxes=BOXES[name], pixels=int(region.sum()),
                          first_hits={names[i]: int(counts[i]) for i in np.argsort(-counts) if counts[i]})
    return info


def main():
    from PIL import Image, ImageDraw, ImageFont

    regions = masks()
    info = check_hits(regions)
    image = Image.open(PREVIEW).convert("RGB")
    if image.size != SHAPE[::-1]:
        raise ValueError("Unexpected Frame 90 preview size")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    colors = {"mountains": "#ffdf61", "forest": "#6befc6", "shrubs": "#ff9fb4"}
    for name, boxes in BOXES.items():
        for x0, y0, x1, y1 in boxes:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=colors[name], width=2)
            label = name.capitalize()
            draw.rectangle((x0, y0 - 21, x0 + draw.textlength(label, font=font) + 12, y0), fill=colors[name])
            draw.text((x0 + 6, y0 - 19), label, fill="black", font=font)
    metadata = dict(
        camera="Frame 90", resolution=list(image.size),
        convention="Top-left origin. Boxes are [x0, y0, x1, y1] with exclusive upper bounds.",
        use="Pool full-frame error maps over all pixels in each region, including background.",
        diagnostic="Archived voxel first hits before coverage, for context only. Zero includes triangles and misses.",
        archive=ARCHIVE.relative_to(ROOT).as_posix(), preview=PREVIEW.relative_to(ROOT).as_posix(),
        regions=info,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "masks.npz", **regions)
    (OUT / "regions.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    image.save(OUT / "preview.png")


if __name__ == "__main__":
    main()
